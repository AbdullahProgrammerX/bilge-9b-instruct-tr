# Araştırma günlüğü

Bu projedeki her aşamanın, bulgunun ve kararın kronolojik kaydıdır. Her kayıt soruyu, yöntemi, kanıtı, alınan kararı ve açık soruları belirtir. Bu belge [RESEARCH_LOG.md](../RESEARCH_LOG.md)'nin tam Türkçe sürümüdür; kayıt numaraları ve tarihler iki sürümde aynıdır. Terim karşılıkları için [GLOSSARY.md](../GLOSSARY.md)'ye bakınız. Teknik raporun birincil kaynağı bu günlüktür.

| # | Tarih | Aşama | Özet |
|---|---|---|---|
| [001](#001--lisans-adlandırma-ve-alan-taraması) | 2026-12-11 | Planlama | Lisans, adlandırma ve alan taraması |
| [002](#002--tokenizer-ve-özel-token-analizi) | 2026-12-11 | Sohbet şablonu | Tokenizer ve özel token analizi → ChatML |
| [003](#003--veri-seti-ve-lisans-denetimi) | 2026-12-11 | Veri | 389 HF veri setinin denetimi → köken kuralı, v0.1 veri karışımı |
| [004](#004--üretici-modeli-açıklanmayan-veri-setlerinin-köken-incelemesi) | 2026-12-11 | Veri | Marul, Atlas ve cisimcik'in kökeni → Marul büyük olasılıkla DeepSeek |
| [005](#005--karar-marul-sft-tr-veriye-dahil-ediliyor) | 2026-12-11 | Veri | Marul-SFT-TR ana karışıma alındı (kabul edilen risk) |
| [006](#006--veri-hattı-v01-ve-token-bütçesi) | 2026-12-11 | Veri | Veri hattı v0.1: 117 bin temiz sohbet, 74,7M token |
| [007](#007--kontaminasyon-temizliği-ve-pilot-kurulumu) | 2026-12-11 | Veri / Eğitim | Resmî BİLGEM değerlendirme setlerine karşı kontaminasyon temizliği; pilot eğitim kurulumu |
| [008](#008--kaggleda-pilot-denemeleri-altyapı-bellek-ve-işlem-hızı) | 2026-12-11 | Eğitim | Kaggle'daki ilk pilot denemeleri: secret'lar, transformers v5 API'si, 2 GPU'lu makinede OOM → DDP ve yalnızca eğitilen konumlarda logit |
| [009](#009--2t4-üzerinde-pilot-koşu-kararlı-ve-yeterince-hızlı-ancak-üretimler-bozuk) | 2026-12-11 | Eğitim | 2×T4 pilotu: 380 token/s, 10 GB, NaN yok, doğrulama kaybı 1,47; üretimler bozuk ve model kendini DeepSeek sanıyor → teşhis |
| [010](#010--teşhis-fp16-sorunsuz-deepseek-kimliği-temel-modelde-tekrar-cezasından-şüpheleniliyor) | 2026-12-11 | Teşhis | fp16 = fp32; Bilge-9B-base'in kendisi DeepSeek olduğunu söylüyor; repetition_penalty 1.1'den şüpheleniliyor |
| [011](#011--kök-neden-tekrar-cezası-araç-tokenları-ve-kimlik-için-düzeltmeler-pilot-2) | 2026-12-11 | Teşhis / Eğitim | Kök neden: generation_config'teki repetition_penalty; eğitilebilir araç tokenı satırları; kimlik seti; pilot 2 |
| [012](#012--iki-dilli-dokümantasyon-sistemi-ve-model-adı-sezgi) | 2026-12-11 | Dokümantasyon / Adlandırma | İki dilli (EN/TR) dokümantasyon sistemi, deney kaydı, rapor taslağı; model adı *Sezgi* |
| [013](#013--geliştirici-adı-abdullah-doğan-ve-marul-kurum-bağlamları) | 2026-12-11 | Veri / Adlandırma | Geliştirici = Abdullah Doğan; Marul şirket/ürün bağlamları atıldı (1.817 satır), kurum ifadeleri yeniden yazıldı |
| [014](#014--pilot-2-araç-etiketleri-kimlik-ve-durma-düzeldi) | 2026-12-12 | Eğitim / Değerlendirme | Pilot 2: `<tool_call>` top-1 %25 → %92, kimlik doğru, 6/6 örnek duruyor; bir kimlik şablonundaki anlatıcı hatası düzeltildi |
| [015](#015--havuz-sezgi-için-yeniden-derlendi-d04-v01-tek-ve-zaman-bütçeli-oturum-olarak-planlandı) | 2026-12-12 | Veri / Eğitim | Havuz Sezgi için yeniden derlendi (110.650 eğitim); v0.1 = 10,25 sa zaman bütçeli, 640 adımlık tek oturum (≈12M token) |
| [016](#016--v01-sonuçları-ayıklanacak-tekrar-yok-başka-bilge-9b-sohbet-modelleri-var) | 2026-12-12 | Eğitim / Veri / İlgili çalışmalar | v0.1: 11,9M token, doğrulama kaybı 1,3654, kayıp temel modelin %18 altında; Marul'da kopya yok; başka Bilge-9B sohbet modelleri var, "ilk" iddiası yok |
| [017](#017--temel-model-sezgi-ve-diğer-bilge-9b-modelleri-için-değerlendirme-düzeneği) | 2026-12-12 | Değerlendirme | Kaldığı yerden sürebilen düzenek: 4 Türkçe benchmark + araç çağrısı, her modele aynı ayarlar; kısa Colab denemesi hazır |
| [018](#018--kısa-colab-denemesi-düzenek-çalışıyor-tool10k-referanslarında-uydurma-argümanlar-var) | 2026-12-12 | Değerlendirme / Veri | Colab düzeneği üç modelde de çalışıyor; Tool10k referansları kullanıcının vermediği argümanlar içeriyor (sohbetlerin %74'ü, üst sınır) |
| [019](#019--eksik-bilgili-eş-istekler-içeren-bağımsız-türkçe-araç-çağırma-testi) | 2026-12-12 | Değerlendirme | Kendi Türkçe araç çağırma testimiz: 160 soru, 50 tam/eksik istek eşi, eğitim havuzuyla ortak araç adı veya istek yok; henüz çalıştırılmadı |
| [020](#020--v02-hazırlığı-oturumlar-arasında-süren-eğitim-kesin-token-sayısı-kaliteyi-etkilemeyen-hızlandırma) | 2026-12-12 | Eğitim | Bölünmüş ve kesintisiz eğitim CPU'da birebir aynı ağırlıkları veriyor; havuzun tamamı 70,5M token (v0.1 hızıyla ≈61 sa); GPU denetimi ve hız ölçümü bekliyor |
| [021](#021--ana-ölçüm-sezgi-v01-temel-model-ve-mert-bilge) | 2026-12-12 | Değerlendirme | 4.964 soru × 3 model: Sezgi v0.1 bizim düzenekte temel modelin üstünde, üç testte Mert-Bilge ile başa baş, HellaSwag'da 8 puan geride; temel modele göre kazancın bir kısmı biçim ve durma |
| [022](#022--v02-ve-yayın-öncesi-yakalanan-iki-hata-sürdürme-çöküyordu-birleştirme-denetimi-yanlış-şeyi-ölçüyordu) | 2026-12-12 | Eğitim / Yayın | Sürdürme GPU'da çöküyordu (sayfalı optimizer durumu); düzeltildi, bölünmüş ve kesintisiz eğitim 2×T4'te birebir aynı. Birleştirme denetimi float32'ye geçti: birleştirme birebir doğru; ilk GGUF üretildi |
| [023](#023--türkçe-araç-çağırma-testi-sezgi-v01-araçları-iyi-çağırıyor-ama-çağırmamayı-bilmiyor) | 2026-12-12 | Değerlendirme | Kendi araç testimiz, 160 soru × 3 model: Sezgi v0.1 bilgisi tam çağrıların 43/50'sini tam doğru yazıyor (Mert-Bilge 7, temel 2), ama eksik değeri yalnızca 1/50 soruyor; üç model de çift ölçütünde başarısız |
| [024](#024--v02nin-araç-verisi-tool10k-uydurmayı-öğretiyor-yalnızca-doğrulanabilen-kısmı-kalıyor) | 2026-12-12 | Veri | Tool10k hiç soru sormuyor ve sohbetlerinin kabaca %60'ında değer uyduruyor (tahmin); v0.2'de yalnızca doğrulanabilen kısmı kalıyor: 3.960 → 1.049, havuz 107.739 |
| [025](#025--geliştiricinin-v01-sohbet-denemesi-akıcı-ama-yüzeysel-çok-adımlı-hesapta-ve-düzeltilmekte-zayıf) | 2026-12-12 | Değerlendirme | Geliştiriciden 23 sohbet sorusu: 6 iyi, 10 kısmen, 7 kötü; tekrar huyu veride yok; eldeki 10.448 matematik sohbetinin yalnızca 537'si havuzdaydı |
| [026](#026--v02-verisi-denetlenmiş-matematik-ve-doğrulanabilir-talimatlar-eklendi-çevirmeni-bilinmeyen-gsm8k-çevirisi-reddedildi) | 2026-12-12 | Veri | 4.133 matematik ve 2.925 doğrulanabilir talimat satırı eklendi: 114.797 sohbet, 71,4M token; GSM8K çevirisi reddedildi (çevirmeni bilinmiyor) |
| [027](#027--v02-eğitim-planı-birkaç-oturuma-bölünen-ve-önce-kendi-hızını-ölçen-tek-bir-eğitim) | 2026-12-12 | Eğitim | Hazır, başlatılmadı: ilk oturum hızı ölçüp eğitimin boyunu belirler; hızlanma olmazsa havuzun yaklaşık %75'i, yaklaşık 1,34 kat hızlanmayla tamamı; küçük setler hep tam kalır |
| [028](#028--eğitim-colab-a100e-taşınıyor-hız-ölçüldü-kendi-gsm8k-çevirimiz-denendi) | 2026-12-12 | Eğitim, veri | A100 80 GB: sıkıştırılmamış ağırlıklarla saniyede 2.653 token, havuzun tamamı yaklaşık 7,5 saat ve 98 işlem birimi; kendi GSM8K çevirimiz için Gemma 4 26B seçildi (denemede 40'ta 38 kabul) |
| [029](#029--gsm8k-çevirimiz-süzüldü-ve-kopan-oturuma-dayanan-bir-colab-eğitimi) | 2026-12-13 | Veri, eğitim | Çevrilen 7.473 GSM8K eğitim sorusunun 6.803'ü bütün süzgeçlerden geçti (+%1,3 token) ve v0.2 için onaylandı; Colab eğitim sürücüsü denendi: çöken ve kaybolan oturum, kesintisiz eğitimle birebir aynı ağırlıkları veriyor |
| [030](#030--kendi-türkçe-beceri-testimiz-v02-ortada-yokken-sabitlenen-300-soru) | 2026-12-13 | Değerlendirme | On konuda 300 yeni soru ve geliştiricinin kendi 29 sorusu; 45 cevap programla hesaplandı; eğitim verisinde hiçbir soru yok; geliştiricinin bulmacalarından birinin iki çözümü çıktı |
| [031](#031--lora-boyutu-seçildi-r64-her-noktada-r16dan-iyi-ve-neredeyse-ek-maliyeti-yok) | 2026-12-13 | Eğitim | Aynı veride r=64, r=16'ya karşı: doğrulama kaybı 1,4211'e karşı 1,4463, 40 eğitim noktasının hepsinde daha düşük, hız aynı; v0.2 için seçildi; sürdürmenin eniyileyici durumunu koruduğu doğrulandı |
| [032](#032--ana-eğitimden-önce-son-denetim-aynı-komut-öldürülüp-sürdürüldü-üç-koruma-eklendi) | 2026-12-13 | Eğitim | 121.600 satırın hepsi denetlendi; ana komut küçük modelle öldürülüp sürdürülünce ağırlıklar birebir aynı; kalıcı ara kayıtlar, bozulan eğitimi durdurma ve Drive'a yeniden deneme eklendi; ana eğitim onaylandı |
| [033](#033--40-gb-ve-üstü-kartlar-için-tek-eğitim-ayarı-ve-eğitimden-sonra-tam-rapor) | 2026-12-13 | Eğitim, değerlendirme | Ana eğitim 40 GB'lık A100'de de yapılabilir, ağırlıklar yine sıkıştırılmadan; eğitimden sonra iş modeli ölçüp bütün eğrileri ve matrisleri yazıyor |
| [034](#034--v02-eğitildi-araç-çağırma-çok-daha-iyi-fen-biraz-daha-iyi-matematik-aynı-a-şıkkına-kayma-var) | 2026-12-14 | Eğitim, değerlendirme | v0.2, 8,6 saatte eğitildi, doğrulama kaybı 1,193; araç testi %69,4 (v0.1: %48,1), ARC +3 puan, matematik aynı, HellaSwag'de A şıkkına kaymayla Mert-Bilge'nin gerisinde; bilgisi eksik isteklerin çoğunda hâlâ değer uyduruyor |
| [035](#035--beceri-testinin-otomatik-bölümü-v02-v01-ile-aynı-düzeyde-ve-mert-bilgenin-gerisinde-a100-sonuçları-t4te-de-geçerli) | 2026-12-14 | Değerlendirme | Beceri testinin 159 sorusundan 98'inde bütün denetimler geçti (v0.1: 99, Mert-Bilge: 112); A100'deki sınav sonuçları T4'te de çıktı; geliştirici için kör puanlama sayfası |
| [036](#036--geliştiricinin-kör-puanları-16-açık-uçlu-soruda-v01-v02-ve-mert-bilge-arasında-ölçülebilir-fark-yok) | 2026-12-14 | Değerlendirme | 48 cevap model adı görülmeden puanlandı: 32 üzerinden v0.1 21, v0.2 19, Mert-Bilge 23, anlamlı fark yok; v0.2'nin kanıtlanmış kazancı araç çağırma |
| [037](#037--yeni-mert-bilge-kıvılcım-arc-ve-hellaswagda-v02nin-önünde-v02-araç-kullanmada-önde-farkın-bir-bölümü-cevap-biçiminden) | 2026-12-14 | Değerlendirme, veri incelemesi | Kıvılcım (yeni Mert-Bilge), v0.2'ye karşı: ARC 69,4'e 63,1 ve HellaSwag 68,3'e 58,0, araçlar 43,8'e 69,4; PIQA, GSM8K ve beceri testinde anlamlı fark yok; ARC farkının çoğu, v0.2'nin harfle cevap vermek istemediği sorularda |
| [038](#038--tercih-eğitiminin-soru-havuzu-cevabını-bir-programın-denetleyebildiği-5000-soru) | 2026-12-14 | Veri | Cevabını bir programın denetleyebildiği dokuz türde 5.000 soru; sınav ve test soruları dışarıda; henüz cevap üretilmedi, eğitim yapılmadı |
| [039](#039--v03-kendi-cevaplarıyla-tercih-eğitimi-iki-tur-araç-çağırmayı-bozdu-dengeli-üçüncü-tur-yayın-şartlarını-sağlıyor) | 2026-12-15 | Veri, eğitim, değerlendirme | v0.2'nin denetlenmiş kendi cevaplarıyla tercih eğitimi (DPO). İlk tur araç çağırmayı durdurdu, ikincisi eksik değerleri uydurdu; dengeli üçüncü tur kuralı sağlıyor. v0.2'ye karşı v0.3: ARC 69,3 (+6,2), HellaSwag 60,5 (+2,4), PIQA 73,2 (+3,7), GSM8K 61,5 (−3,2, anlamsız), araçlar 67,5 (−1,9, anlamsız), beceri testi 99; her cevap artık harfle başlıyor; araçtaki kazanç bağımsız araç testine taşınmadı |
| [040](#040--türkçe-araç-testi-yayına-hazırlandı-640-kararın-640ında-bizimkiyle-aynı-sonucu-veren-bağımsız-bir-puanlayıcı) | 2026-12-16 | Değerlendirme | Günlük 019'daki araç testi standart sohbet biçiminde bir veri seti olarak paketlendi (CC BY 4.0); bağımsız puanlayıcı dört modelin kayıtlı her cevabında bizimkiyle aynı, Sezgi'nin şablonu standart biçimi testlerdeki istemlerin tam aynısına çeviriyor; yayın geliştiricinin gözden geçirmesini bekliyor |

---

## 001 · Lisans, adlandırma ve alan taraması
**Tarih:** 2026-12-11 (Bilge modellerinin yayımlandığı gün) · **Aşama:** Planlama

**Soru.** Bilge-9B-base yasal olarak ince ayarlanıp yazarın adıyla yayımlanabilir mi? Hangi veri kaynaklarına izin veriliyor? Alanda neler mevcut?

**Yöntem.** Birincil kaynaklar okundu: [bilge.gov.tr/license](https://bilge.gov.tr/license) (Bilge Topluluk Lisansı 1.0 ile 2026-12-01'den beri yürürlükte olan Marka ve Adlandırma Politikası v1.0), [bilge.gov.tr/terms-of-use](https://bilge.gov.tr/terms-of-use/) ve [BILGEM-AI](https://huggingface.co/BILGEM-AI) Hugging Face organizasyonu.

**Bulgular.**
1. **Lisans.** Bilge-9B-base, *Bilge Community License 1.0* (`bilge-community-1.0`) lisansını kullanır. Bu lisans Apache-2.0 artı ek koşullardan oluşur; SPDX "Apache-2.0" ile aynı *değildir*. 6. madde türev çalışmalara ve bunların dağıtımına izin verir.
2. **Atıf.** Her dağıtımda ve her kamuya açık ürün veya hizmette, https://bilge.gov.tr/license bağlantısıyla birlikte "Built with Bilge" ibaresi model kartında ya da belgelerde yer almalıdır. Türkçe karşılık olarak "Bilge ile geliştirilmiştir" kabul edilir.
3. **Adlandırma.** Ad, yazarın kendi adı veya markasıyla başlamalı; "Bilge" yalnızca ikinci sırada yer alabilir. İzin verilen örnekler: `Acme-Bilge-Instruct-TR`, `Mahmut-Bilge-1B-Chat`. Yasak örnekler: `Bilge-9B-Instruct-v2`, `Bilge-Vision`. Yayın, TÜBİTAK veya BİLGEM'in onayını ima etmemelidir.
4. **Çıktılarla eğitim, çelişen koşullar.** Lisansın 7. maddesi, çıktıların rakip olanlar dahil her türlü modeli eğitmek için kullanılmasına izin verir. Kullanım Koşulları §4.1(o) ise Bilge'yi taklit eden rakip bir model eğitmek amacıyla çıktıların sistematik olarak toplanmasını yasaklar.
5. **27B modeller Gemma tabanlıdır** ve *Gemma Kullanım Koşulları* ile Bilge'nin ek koşullarına tabidir. Gemma koşullarına göre Gemma çıktılarıyla eğitilen modeller (damıtma) Gemma model türevi sayılabilir. Bu nokta Gemma koşul metniyle henüz yeniden doğrulanmadı.
6. **Mevcut durum.** BILGEM-AI organizasyonunda 3 model listeleniyor: Bilge-9B-base, Bilge-gemma3-27b-translate ve Bilge-embedding-1B. **Kamuya açık bir 27B-it veya talimat modeli** bulunamadı. Organizasyon ARC-Challenge-TR, GSM8K-TR, HellaSwag-TR ve PIQA-TR değerlendirme setlerini yayımlıyor. **BFCL-TR** (Türkçe araç çağırma kıyaslama testi) görülmedi.
7. **Bildirilen temel model puanları** (model kartından): ARC-TR 54,35, GSM8K-TR 51,48, HellaSwag-TR 58,40, PIQA-TR 72,91, Ortalama 59,29.
8. **Rekabet.** Yayın gününde bir topluluk HF Space'i (`tamerkanak/turkce-sohbet-demo`) Bilge-9B'yi kullanmaya başlamıştı bile.

**Kararlar.**
- Gemma tabanlı 27B modellerle sentetik eğitim verisi **üretilmeyecek** (bulgu 4 ve 5).
- Kapalı model çıktısı (GPT, Claude vb.) içeren veri setleri, çevrilmiş olanlar dahil, **kullanılmayacak**.
- İzinli lisanslı insan yazımı veriler, izinli lisanslı İngilizce fonksiyon çağırma verilerinin çevirileri ve şablon tabanlı sentetik araç çağırma verileri tercih edilecek.
- Yayın adı `<Yazar>-Bilge-9B-Instruct-TR` kalıbını izleyecek.
- Türkçe bir araç çağırma kıyaslama testi yoksa, bunu oluşturmak başlı başına bir proje katkısı olacak.

**Açık sorular.**
- Gemma'nın "Model Derivatives" tanımının birebir metnini edinmek.
- BFCL-TR'nin herhangi bir yerde var olup olmadığını doğrulamak.
- Unsloth'un `transformers>=5` ve bu boyuttaki `qwen3` mimarisini desteklediğini doğrulamak.

---

## 002 · Tokenizer ve özel token analizi
**Tarih:** 2026-12-11 · **Aşama:** Sohbet şablonu

**Soru.** Talimat modeli hangi sohbet biçimini kullanmalı? Temel model hangi özel tokenları gerçekten tanıyor?

**Yöntem.**
- [`scripts/check_tokenizer.py`](../../scripts/check_tokenizer.py) yapılandırmayı, özel tokenları ve BOS/EOS davranışını kontrol eder.
- [`scripts/probe_special_token_embeddings.py`](../../scripts/probe_special_token_embeddings.py), ~18 GB'lık ağırlıkların tamamını indirmeden, safetensors parçaları üzerinde HTTP aralık istekleriyle `embed_tokens` ve `lm_head`'in tek tek satırlarını okur. Her özel tokenın satırının L2 normunu sıradan sözcük dağarcığı tokenlarıyla karşılaştırır. Normu rezerve token düzeyinde kalan bir token eğitilmemiştir.

**Bulgular.**
- Mimari: `qwen3`. Sözcük dağarcığı: 144.000. Gömmeler bağlı (tied) değil. Tokenizer ile birlikte bir sohbet şablonu gelmiyor.
- BOS = `<|im_start|>` ve kodlama sırasında **otomatik olarak eklenir**. EOS = `<|im_end|>`. PAD = `<|pad|>`, EOS'tan ayrıdır.
- Türkçe tokenizasyon verimliliği örnek bir cümlede token başına yaklaşık 4,2 karakterdir.

| ID | Token | Gömme normu | lm_head normu | Eğitilmiş mi? |
|---|---|---|---|---|
| 0 | `<\|im_start\|>` | 1,71 | 3,07 | ✅ (belge BOS'u) |
| 1 | `<\|im_end\|>` | 1,02 | 4,55 | ✅ (belge EOS'u) |
| 2 | `<\|pad\|>` | 0,42 | 2,51 | ❌ çok az |
| 3–5 | `<\|start_header_id\|>`, `<\|end_header_id\|>`, `<\|eot_id\|>` | 0,33–0,45 | ~2,5 | ❌ çok az |
| 6–7 | `<tool_call>`, `</tool_call>` | 0,25 | 2,45 | ❌ (rezerve ile aynı) |
| 8–255 | `<\|bilge_reserved_special_token_N\|>` | 0,25 | 2,45 | ❌ |
| ref. | sıradan tokenlar (ID 1000, 5000, 50000, 120000) | 1,64–2,30 | 4,13–5,87 | ✅ |

**Yorum.**
- Ön eğitimde yalnızca `<|im_start|>` ve `<|im_end|>` gradyan sinyali almıştır.
- Llama-3 tarzı başlık tokenlarının ve `<tool_call>`'ın varlığı, BİLGEM'in bunları ileride bir talimat biçimi için ayırdığını düşündürür; ancak temel modelde fiilen eğitilmemişlerdir.

**Kararlar.**
- **ChatML** biçimi kullanılacak. Ayraçları eğitilmiştir ve `<|im_end|>` zaten durdurma tokenıdır. Tam tanım: [CHAT_TEMPLATE.md](../CHAT_TEMPLATE.md).
- İşlenmiş sohbetler `add_special_tokens=False` ile tokenize edilecek; böylece BOS tokenı iki kez eklenmeyecek.
- Araç çağırma için `<tool_call>`/`</tool_call>` korunacak ve `embed_tokens` ile `lm_head`'in 6–7 numaralı satırları LoRA eğitiminden önce ortalama ile başlatılacak. Bu, A varyantıdır.
- Planlanan ablasyonlar: B, PEFT `trainable_token_indices` ile yalnızca 6–7 satırlarını eğitir; C, özel tokenlar yerine kod bloğu içinde düz metin JSON kullanır.

**Açık sorular.**
- Ortalama ile başlatılan `<tool_call>`, LoRA SFT'den sonra güvenilir biçimde üretiliyor mu? Pilot koşuda ölçülecek.

---

## 003 · Veri seti ve lisans denetimi
**Tarih:** 2026-12-11 · **Aşama:** Veri

**Soru.** Bilge lisansıyla yayımlanacak bir modele hangi Türkçe talimat, sohbet ve araç çağırma veri setleri yasal ve temiz biçimde girebilir?

**Yöntem.**
1. [`scripts/scan_hf_datasets.py`](../../scripts/scan_hf_datasets.py) 15 Hub araması yaptı (`tr` dili × instruct, chat, alpaca, sft, function, tool, ayrıca İngilizce fonksiyon çağırma sorguları). En az 20 indirmesi olan her veri setini (**389 veri seti**) tuttu, lisans etiketini kaydetti ve her kartı kapalı model, açık model, çeviri ve sentetik veri ifadeleri için düzenli ifadelerle işaretledi. Çıktı: [dataset_scan_2026-12-11.csv](../dataset_scan_2026-12-11.csv).
2. 263 veri seti Türkçe olarak etiketliydi; çoğu ön eğitim, konuşma veya makine çevirisi derlemiydi. **31** talimat, sohbet veya araç çağırma adayı kısa listeye alındı ve gerçek üretici ya da çevirmen modeli ile çevrilmiş verilerin kaynaklarını bulmak için **her kart elle okundu**.
3. Türkçe satırlar sayıldı (datasets-server API'si; `aya_dataset` ve `oasst2` yerelde yüklendi).
4. Web kontrolleri Gemma 4 lisansını, Llama 3.1 çıktı maddesini ve Türkçe bir BFCL'nin varlığını kapsadı.

**Bulgular.**
1. **Lisans etiketi yeterli değil.** Apache-2.0 veya MIT lisanslı pek çok veri seti kapalı modellerce yazılmış ya da GPT ile üretilmiş kaynaklardan çevrilmiş. Örnek: InstrucTurca (CC-BY-SA) Arctic (Apache-2.0) ile çevrilmiş, ancak kaynakları arasında GPT çıktısı olan OpenOrca ve tiny-codes var.
2. **Llama 3.1+ çıktıları Bilge adlandırmasıyla uyumsuz.** Llama lisansı türev model adlarının "Llama" ile *başlamasını* şart koşar; Bilge ise yazarın adıyla başlamasını ister. Llama ile üretilmiş setler (smoltalk, everyday-conversations ve diğerleri) dışarıda bırakıldı.
3. **Gemma 4, Gemma 1–3'ün aksine Apache-2.0'dır** (Mart 2026). Gemma 4 ile üretilmiş veriler temizdir; Bilge-27B (Gemma 3) dışarıda kalmaya devam eder.
4. **Üretici modelin açıklanmaması yaygın.** Birkaç yüksek kaliteli Türkçe set (Marul-SFT-TR, Turkce-Atlas-Instruct, turkish-chat-max-25k) kendisini yazan modeli belirtmiyor.
5. **Bulunan temiz Türkçe kaynaklar:**
   - EuroMultiSynth-Instruct `tr`: **236.352** satır, Gemma-4-31B tarafından doğrudan Türkçe yazılmış ve Qwen3.6-27B tarafından hakem puanlaması yapılmış. Apache-2.0.
   - aya_dataset Türkçe: **4.046** insan yazımı satır. Apache-2.0.
   - atasoglu/turkish-tool-calling-10k: **10.875** satır, tamamı Qwen3-235B-A22B-2507 ile üretilmiş. MIT.
6. **Çeviri için temiz İngilizce araç çağırma kaynağı:** Toucan-1.5M (Apache-2.0); 495 gerçek MCP sunucusu üzerinde Qwen3-32B ve Kimi-K2 yörüngeleri.
7. **Türkçe araç çağırma kıyaslama testi yok.** Ne Hub'da ne web aramasında bulundu. En yakın emsal, makine çevirisiyle hazırlanmış Tayca bir BFCL'dir (OpenJAI, arXiv 2510.06847). Bağımsız bir yazar xLAM türevi Türkçe bir seti ölçmüş ve sınırlılıklarını dürüstçe yayımlamış; bu yararlı bir önceki çalışmadır.
8. İnsan yazımı Türkçe sohbet verisi kıt: oasst2'de yalnızca 37 Türkçe mesaj var.

**Kararlar.**
- [DATA_LICENSES.md](../DATA_LICENSES.md)'deki **öğretmen model politikası** benimsendi. Kullanılabilir üreticiler: yalnızca Apache veya MIT lisanslı açık modeller. Kullanılamaz: kapalı API'ler, Llama, Gemma 1–3, açıklanmamış üreticiler.
- Örnekler incelendikten sonra kesinleştirilecek, yaklaşık 20 bin örnekli planlanan v0.1 veri karışımı:

  | Bileşen | Kaynak | Hedef |
  |---|---|---|
  | Genel talimat ve sohbet | EuroMultiSynth-Instruct `tr`, en yüksek hakem puanları, tekilleştirilmiş ve alanlara dengeli | ~12 bin |
  | İnsan yazımı Türkçe | aya_dataset Türkçe (tamamı) | ~4 bin |
  | Araç çağırma (TR) | turkish-tool-calling-10k, şema doğrulamalı | ~4 bin |
  | Araç çağırma (Türkiye'ye özgü) | kendi sentetik verimiz: e-Devlet, kargo, eczane ve döviz senaryoları, Apache öğretmen | sonra |

- **Türkçe araç çağırma kıyaslama testi = proje katkısı.** BFCL'nin AST kategorileri çevrilecek (Gorilla deposunun lisansı doğrulanacak); yalnızca doğal dil alanları Apache veya MIT lisanslı bir modelle çevrilecek. Bir örneklem elle kontrol edilip ayrı bir veri seti olarak yayımlanacak.
- Marul-SFT-TR yazarlarıyla üretici model konusunda iletişime geçilecek. Temiz çıkarsa set, çok turlu sohbet ve araç çağırma derinliği katacak.

**Açık sorular.**
- When2Call ve ToolACE'in üretici modellerini makalelerinden öğrenmek.
- barandinho alt setlerinin istem (prompt) kökenini öğrenmek.
- BFCL / Gorilla deposunun lisansını doğrulamak.
- EuroMultiSynth hakem puanlarının `tr` yapılandırmasındaki dağılımını kontrol etmek.

---

## 004 · Üretici modeli açıklanmayan veri setlerinin köken incelemesi
**Tarih:** 2026-12-11 · **Aşama:** Veri

**Soru.** Üç değerli Türkçe SFT seti kendisini yazan modeli belirtmiyor: Marul-SFT-TR, Turkce-Atlas-Instruct ve turkish-chat-max-25k. Kullanılabilecek kadar köken bilgisi elde edilebilir mi?

**Yöntem.**
1. **Depo incelemesi:** dosya listeleri, commit geçmişi, HF tartışmaları, NOTICE dosyaları ve Türkçe README'ler.
2. **Yazar geçmişi:** her yazarın başka yerlerde yayımladığı model ve veri seti kartları ve daha önce veri üretme biçimleri.
3. **Veri parmak izi**, üç setin tüm satırları üzerinde:
   - API'ye göre değişen araç çağrısı kimlik biçimleri (`call_…`, `toolu_…` vb.);
   - inkâr bağlamları hariç tutularak, "Ben Claude'um" veya "OpenAI tarafından geliştirildim" gibi inkâr içermeyen kimlik beyanları;
   - asistan içeriğinde ve akıl yürütmesinde marka adları.
4. Rastgele sohbetlerden **kalite örneklemesi**.

**Bulgular.**

| | Marul-SFT-TR | Turkce-Atlas-Instruct | turkish-chat-max-25k |
|---|---|---|---|
| Satır | 99.847 sohbet | 336.146 | 24.543 |
| Karttaki üretim bilgisi | Ayrıntılı tarif hattı + hakem model (puan ≥ 8/10, %43 kabul), ancak model adı yok | Yüklemeden 3 ay sonra bir inceleyici tarafından yazılmış; "bağımsız hak incelemesi yapılmadı"; hukuki inceleme öneriyor | "Üçüncü taraf LLM hizmetleri" |
| Yazar geçmişi | Aynı yazarın Yedikule-202M-Instruct kartı, sentetik setinin **"DeepSeek V4 Flash ile üretilmiş"** olduğunu söylüyor ve her kaynağın lisansını belgeliyor | Aynı yazarın Turkish-SFT-Dataset-v1.0'ı: **Claude Opus 4.1 %10, Claude Sonnet 4.5 %20**, gpt-oss-120b %30, Kimi-K2 %15 | Yazarın modelleri Qwen3.5 ince ayarları; veri üretimi açıklaması yok |
| Araç çağrısı kimlikleri | Hepsi `null` (silinmiş) | yok | yok |
| Kimlik sızıntısı (inkâr dışı) | **0** (80 marka adı, hepsi inkâr veya kimlik eğitimi bağlamında) | **0** (bir yanlış pozitif: "Kubernetes … Google tarafından geliştirilmiş") | **0** |
| Kalite (örneklem) | Çok doğal Türkçe, çok turlu (%86'sı ≥ 2 kullanıcı turu), gerçekçi kullanıcı üslupları; araç satırları araç *çağırmamayı* da öğretiyor | Şablonlu "S: … C:" okuduğunu anlama tarzı | Kısa cevaplı görevler (medyan 26 kelime) |

**Yorum.**
- *Marul-SFT-TR* bulunan en değerli Türkçe SFT kaynağıdır: doğrudan Türkçe yazılmış, çok turlu, 16,7 bin araç sohbeti içeriyor ve bir hakem filtresinden geçmiş.
- Marul'da sızıntı olmaması özenli üretim ve temizliği gösterir, ancak hangi modelin kullanıldığını **kanıtlayamaz**: temizlenmiş bir kapalı model çıktısı da aynı görünürdü.
- Yazarın DeepSeek V4 Flash kullanımını belgelemiş olması ve şeffaf lisanslama alışkanlığı, açık bir üretici modeli olası kılar; ancak bu doğrulanmış değildir.
- *Atlas*: Yazar kardeş bir veri seti için Claude kullandığını belgelemiş; risk yüksek.
- *turkish-chat-max-25k*: Kökeni belirlenemiyor ve Marul'a pek bir şey eklemiyor.

**Kararlar.**
- **Marul-SFT-TR:** Yazara (Ahmet Karakuş, Marul AI) veri setinin HF tartışma sayfası üzerinden üretici ve hakem modeller sorulacak.
  - Cevap Apache veya MIT lisanslı modeller (örneğin DeepSeek) olursa, v0.1'e ana bileşen olarak alınacak.
  - O zamana kadar veri hattı seti bir bayrak arkasında destekleyecek (`--include-marul`); böylece varlığı/yokluğu ablasyonla ölçülebilecek.
  - Doğrulama olmadan yayımlanan bir modele girmeyecek.
  - Kullanılırsa ön işleme: sistem istemlerindeki "Yedikule" ve "Marul AI" değiştirilecek, kimlik satırları atılacak, NOTICE atfı korunacak ve model kartında "Marul-SFT-TR by Ahmet Karakuş (Marul AI)" olarak anılacak.
- **Turkce-Atlas-Instruct:** dışarıda bırakıldı.
- **turkish-chat-max-25k:** dışarıda bırakıldı (düşük öncelik). Daha sonra sorulabilir.

**Açık sorular.**
- Marul yazarının cevabı.
- Üretici belli olduğunda DeepSeek V4 ailesinin lisansının doğrulanması.

---

## 005 · Karar: Marul-SFT-TR veriye dahil ediliyor
**Tarih:** 2026-12-11 · **Aşama:** Veri

**Soru.** Marul-SFT-TR, yazar üretici modeli doğrulamadan kullanılmalı mı?

**Karar.** Evet. Proje sahibi seti ana v0.1 karışımına almaya ve kalan riski kabul etmeye karar verdi. Gerekçeler:
- Dolaylı kanıtlar DeepSeek'i işaret ediyor: aynı yazar daha önceki bir sentetik set için DeepSeek V4 Flash kullandığını belgeliyor.
- 99.847 sohbette inkâr dışı kimlik sızıntısı sıfır.
- Set Apache-2.0 lisanslı ve NOTICE atıf şartını karşılamak kolay.
- Değeri çok yüksek: doğrudan Türkçe yazılmış çok turlu sohbet ve araç çağırma verisinin tek büyük kaynağı.

**Risk yönetimi.**
- Köken sorusu yine de yazara iletilecek; cevap buraya eklenecek.
- Yazar kapalı bir üretici model bildirirse Marul çıkarılacak ve model onsuz yeniden eğitilecek. Veri hattı bunun için bir anahtar barındırıyor (`--no-marul`).
- Model kartı, Marul'un üreticisinin açıklanmadığını belirtecek ve dolaylı kanıtları sıralayacak.
- Ön işleme: sistem istemlerinde "Yedikule" ve "Marul AI" yeniden adlandırılacak, kimlik satırları atılacak ve "Marul-SFT-TR by Ahmet Karakuş (Marul AI)" atfı yapılacak.
- Marul'un katkısını ölçmek ve Marul'suz bir yedek model bulundurmak için varlığı/yokluğu ablasyonu yine de yapılacak.

---

## 006 · Veri hattı v0.1 ve token bütçesi
**Tarih:** 2026-12-11 · **Aşama:** Veri

**Soru.** Dört kaynak ayrıntılı olarak nasıl görünüyor? Tek bir eğitim biçimine nasıl dönüştürülmeli ve bir T4 bütçesine ne kadar veri sığar?

**Yöntem.**
- `scripts/download_raw.py` ham dosyaları indirir (~870 MB).
- `scripts/build_sft_data.py` dönüştürür, temizler, doğrular, tekilleştirir ve Bilge tokenizer'ı ile token sayar. Atılan her satırın gerekçesi `docs/data_stats_v0.1.json` içinde sayılır.
- ChatML işleme ve yalnızca asistan etiket maskesi, eğitim kodunun da içe aktardığı `bilgetr/chat_format.py` içindedir. `tests/test_chat_format.py` maskeyi, araç çağrısı işlemeyi ve `<|im_start|>`'ın iki kez eklenmediğini kontrol eder; ayrıca parça parça tokenize etmenin, metnin tamamını tokenize etmekle aynı kimlikleri verdiğini doğrular. Tüm testler geçiyor.

**Kaynaklara dair bulgular.**
- **Marul-SFT-TR:**
  - 291 bin asistan turunun her biri bir `reasoning_content` alanı (kısa bir Türkçe planlama izi) taşıyor.
  - 16,7 bin satır araç tanımlıyor; 12,8 bini gerçekten araç çağırıyor. Kalan ~3,9 bin satır araç *çağırmamayı* öğretiyor; bu yararlı.
  - Araç çağrılarında kimlik yok ve araç sonuçları gerçekçi JSON.
- **Marul'daki kimlik:**
  - Sistem istemleri personayı 13,5 bin farklı ifadeyle adlandırıyor ("Sen Yedikule'sin, Marul AI'ın ...").
  - 8,9 bin kullanıcı turu asistana "Yedikule" diye hitap ediyor.
  - 2,3 bin satır, bizim modelimiz için yanlış olan bilgiler içeren asistan kimlik beyanları barındırıyor (202M parametre, sıfırdan eğitim, 2048 bağlam) ve `gorsel.marul.ai` üzerinde sahte görsel URL'leri var.
- **Çok anlamlı sözcükler:**
  - "marul" aynı zamanda sebze: 373 asistan turu bunu yemek tariflerinde kullanıyor.
  - "Yedikule" aynı zamanda İstanbul'da bir hisar ve semt.
  - Basit bir düzenli ifade ikisini de bozardı. Son kurallar yalnızca kurum biçimlerini (`Marul AI`, `marulai`, `marul.ai`) eşliyor ve hisar/zindan/kale/semt/... ile devam eden "Yedikule"yi atlıyor.
- **Türkçe biçimbilim kısıtı:** Yerine konan persona adı ön ünlüyle (e/i) bitmeli. Aksi halde kesme işaretinden sonra yazılı ekler (`'sin`, `'ye`, `'nin`) yanlış olur. Betik bunu zorunlu kılıyor. Yer tutucular "Lale" ve "Lale Lab"; nihai ad yayından önce seçilecek.
- **EuroMultiSynth:** Tüm satırlar tek tur. 236.352 satırın 227.907'sinin hakem puanı 10. Alanlar geniş (soru-cevap, beyin fırtınası, kodlama, yazma, çeviri, matematik, ...).
- **turkish-tool-calling-10k:**
  - Her satır tek bir kullanıcı turu ile çağrılardan oluşuyor; araç sonucu veya nihai cevap yok. Dolayısıyla eğitim hedefi çağrının kendisi.
  - 3,5 bin satır setin kendi hakemince reddedilmiş veya düşük puanlanmış.
  - 320 satırda argüman JSON'u bozuk (örneğin fazladan `}`).
  - Kabul edilen bazı satırlar argüman değeri uyduruyor: ilk satır, kullanıcı tarih vermediği halde "2023-10-04" tarihini kullanıyor. Bu kaynağın bilinen bir zayıflığı; araç çağırma değerlendirmesi argüman uydurmayı ölçmeli.
- **Aya:** 4.046 Türkçe satır. Bazı cevaplar çok kısa (98 satır 20 karakterin altında).

**Kararlar.**
- `reasoning_content`, düşünme modu olmayan v0.1 için atıldı. Olası bir "düşünen" varyant için ham veride duruyor.
- Marul: asistan kimlik ifadesi içeren satırlar (2.332) ve araç sonuçları sahte Marul hizmetlerinden gelen satırlar (6) atıldı. Persona sistem ve kullanıcı turlarında yeniden adlandırıldı.
- EuroMultiSynth: yalnızca hakem puanı = 10, ardından rastgele üst sınır.
- tool10k: hakem `accept` ve puan ≥ 0,9, en fazla 6 çağrı ve şema doğrulaması (bilinen araç adı, argüman nesnesi, zorunlu anahtarlar mevcut).
- Tüm kaynaklar için doğrulama: rol sırası, boş tur olmaması ve her araç sonucunun bir çağrıyı izlemesi.
- Normalleştirilmiş ilk kullanıcı turu üzerinde kaynaklar arası birebir tekilleştirme 485 satırı çıkardı.

**Sonuçlar (`docs/data_stats_v0.1.json`).**

| Kaynak | Ham | Tutulan | Toplam token | Eğitilen (asistan) token | p50 / p95 / maks token |
|---|---|---|---|---|---|
| Marul-SFT-TR | 99.847 | 97.249 | 64,8M | 35,6M | 622 / 1239 / 1897 |
| EuroMultiSynth (üst sınır 12 bin) | 236.352 | 12.000 | 6,3M | 4,7M | 509 / 831 / 1146 |
| Aya (tr) | 4.046 | 3.724 | 0,30M | 0,21M | 67 / 199 / 550 |
| tool-calling-10k (üst sınır 4 bin) | 10.875 | 4.000 | 3,2M | 0,38M | 813 / 1339 / 2355 |
| **Toplam** | | **116.973** | **74,7M** | **40,9M** | |

- Yalnızca bir eğitim örneği 2048 tokendan uzun; dolayısıyla `max_seq_length = 2048` neredeyse hiçbir şey kaybettirmiyor ve T4 belleğinden tasarruf sağlıyor.
- Araç satırları çoğunlukla istemden oluşuyor: şemaları içeren sistem istemi, bir tool10k satırının tokenlarının %88'ini oluşturuyor.

**Token bütçesi (tahmin, pilotta ölçülecek).**
- Tek bir T4'te 9B bir modelin QLoRA'sı kabaca 400–600 token/s, yani saatte yaklaşık 1,5–2M token.
- Havuzun tamamı (74,7M token) epoch başına yaklaşık 40–50 GPU saati sürer; bu, haftalık Kaggle kotasından (30 saat) fazla.
- Bu nedenle v0.1 eğitim karışımı Marul'dan örneklem alacak ve çok turlu ve araç satırlarına öncelik verecek. Hedef: yaklaşık 20–25M token (~12–15 saat), kontrol noktasından devamla iki Kaggle oturumuna bölünmüş. Kesin boyut, pilot gerçek işlem hızını ölçtükten sonra belirlenecek.

**Açık sorular.**
- Gerçek T4 işlem hızı (pilot).
- Marul örnekleme stratejisi: tekdüze mi, yoksa araç ve çok turlu satırlara ağırlık verilerek mi.
- Eğitimden önce değerlendirme setlerine (ARC-TR, GSM8K-TR, HellaSwag-TR, PIQA-TR) karşı kontaminasyon temizliği. **Bu mutlaka yapılmalı.**

---

## 007 · Kontaminasyon temizliği ve pilot kurulumu
**Tarih:** 2026-12-11 · **Aşama:** Veri / Eğitim

**Soru.** Eğitim verisi değerlendirme kıyaslama testlerini içeriyor mu? Kaggle T4'te ilk eğitimi çalıştırmak için neler gerekiyor?

**Değerlendirme setleri.**
- Bilge-9B-base kartı değerlendirme veri setlerini adlandırmıyor. BILGEM-AI organizasyonu bunları HF'de yayımlıyor; bu nedenle şimdi kontaminasyon temizliği, ileride de değerlendirme için kullanılıyorlar:
  - [ARC-Challenge-TR](https://huggingface.co/datasets/BILGEM-AI/ARC-Challenge-TR): 1.172 test öğesi, CC-BY-SA-4.0.
  - [GSM8K-TR](https://huggingface.co/datasets/BILGEM-AI/GSM8K-TR): 1.319 test öğesi, MIT.
  - [Hellaswag-TR](https://huggingface.co/datasets/BILGEM-AI/Hellaswag-TR): 1.554 doğrulama öğesi; doğrudan Türkçe nasıl-yapılır ve soru-cevap metinleri.
  - [PIQA-TR](https://huggingface.co/datasets/BILGEM-AI/PIQA-TR): 1.838 doğrulama öğesi ve 150 az-örnekli (few-shot) öğe.
- Aynı setleri kullanmak puanlarımızı temel model kartıyla doğrudan karşılaştırılabilir kılar.
- Setler kanarya GUID'leri taşıyor ve üzerlerinde eğitim yapılmamasını istiyor.

**Yöntem (`scripts/decontaminate.py`).**
- Türkçeye duyarlı normalleştirme (İ/I işleme, noktalama kaldırma).
- Her değerlendirme metin alanı (soru, seçenekler, çözüm; hem Türkçe hem İngilizce) dizinlenir:
  - en az 13 kelimelik alanlar: tüm 13-gramları;
  - 8 ile 12 kelime arası alanlar: alanın tamamı;
  - daha kısa alanlar fazla genel olduğu için atlanır (8.160 ARC ve 5.337 PIQA alanı).
- Herhangi bir mesajı dizinlenmiş bir n-gram veya kanarya GUID'i içeren eğitim kaydı çıkarılır. 8 tokenlık bir önek ön filtresi sayesinde tam bir geçiş yaklaşık 40 saniye sürer.

**Bulgular.**
- İlk geçiş (006'daki veri üzerinde): 6 eşleşme.
  - 5 Aya kaydı HellaSwag-TR ile **gerçek kontaminasyondu**. HellaSwag-TR bağlamları Türkçe web soru-cevap parçalarından geliyor ve insan yazımı Aya cevapları aynı paragrafları kopyalamış; örneğin gebelikte kilo alımı ve aft paragrafları. Bir Aya cevabı 10 HellaSwag öğesiyle eşleşti.
  - 1 Marul kaydı bir ARC seçeneğiyle eşleşti ("Aynı hız ve yönde hareket etmeye devam eder."). Bu genel bir fizik cümlesi ve büyük olasılıkla yanlış pozitif.
- İnceleme ikinci bir kimlik sorununu ortaya çıkardı: 3.632 Marul **sistem istemi** Yedikule'nin model bilgilerini belirtiyor ("sıfırdan eğitilmiş", "202 milyon parametre", "2048 token"). Sistem turları eğitilmiyor, ancak model yanlış bilgiler altında davranmayı öğrenirdi. Bu satırlar artık atılıyor (`system_false_model_facts`). ARC ile eşleşen satır da bunların arasındaydı.
- Son geçiş: 5 kayıt çıkarıldı (Aya ↔ HellaSwag-TR), 23 farklı HellaSwag öğesi söz konusu. GSM8K, PIQA veya kanarya eşleşmesi yok. Ayrıntılar `docs/decontamination_v0.1.json` içinde.
- **Sınırlılık:** n-gram eşleştirme yalnızca birebir örtüşmeyi bulur. Farklı çevrilmiş bir GSM8K veya ARC öğesi bulunamaz. Anlamsal (gömme tabanlı) bir kontrol ileride eklenebilir.

**Nihai v0.1 havuzu.** 112.221 eğitim ve 1.133 doğrulama sohbeti, yaklaşık 72M token. Marul: 93.635 satır. İstatistikler `docs/data_stats_v0.1.json` içinde.

**Pilot eğitim kurulumu.**
- `scripts/train_sft.py` düz transformers, PEFT ve bitsandbytes kullanıyor; çünkü Bilge transformers ≥ 5 gerektiriyor ve Unsloth'un bunu desteklediği doğrulanmadı.
- Ayarlar:
  - Çift nicemlemeli 4-bit NF4; fp16 hesaplama (T4'te bf16 yok); fp32 LoRA ağırlıkları.
  - Tüm dikkat ve MLP izdüşümlerinde LoRA r=16, α=32.
  - Gradyan kontrol noktası, sayfalı 8-bit AdamW, kosinüs öğrenme oranı 2e-4, en fazla 2048 uzunluk.
  - `<tool_call>` satırları ortalama ile başlatılmış (A varyantı).
- Bellek tahmini: 4-bit gövde için yaklaşık 3,9 GB, fp16 gömmeler ve lm_head (her biri 144k × 4096) için 2,4 GB, LoRA ve optimizer'ı için 0,75 GB, artı aktivasyonlar ve fp32 logitler. T4'ün 15 GB'ının toplam 10–11 GB'ı.
- `notebooks/kaggle_pilot.ipynb` depoyu klonlar, veriyi ham kaynaklardan yeniden oluşturur, kontaminasyonu temizler ve 2.000 örnek üzerinde 120 adım eğitir. Token/s, en yüksek bellek, doğrulama kaybı ve örnek üretimleri (sohbet, matematik, bir araç çağrısı) raporlar.
- **İzlenecek risk:** Bilge bf16 ile eğitildi. fp16 aktivasyonları taşabilir ve NaN kayıplar üretebilir. Bu olursa yedek seçenekler: norm katmanlarını veya lm_head'i fp32'de tutmak ya da bf16 destekli bir GPU'da eğitmek.

**Açık sorular.** v0.1 veri boyutunu belirleyecek pilot işlem hızı ve fp16'nın kararlı olup olmadığı.

---

## 008 · Kaggle'da pilot denemeleri: altyapı, bellek ve işlem hızı
**Tarih:** 2026-12-11 · **Aşama:** Eğitim

**Soru.** Bilge-9B'nin QLoRA SFT'si Kaggle T4'lerde çalışır mı ve ne hızda?

**Altyapı bulguları (koşu 1–4).**
- Notebook, kodu özel bir Kaggle veri setinden (`bilge-9b-instruct-tr-code`) okuyor. Bu, commit kimliği `CODE_VERSION` içinde bulunan, bu deponun bir anlık görüntüsü. `scripts/kaggle_sync_code.sh` onu yüklüyor.
- **Bir notebook sürümü CLI ile gönderildiğinde (`kaggle kernels push`) Kaggle secret'ları düşüyor.** Bu durumda `HF_TOKEN` `HTTP 400` ile başarısız oluyor ve koşu duruyor. Koşu 1, 2 ve 4 bu şekilde başarısız oldu. Benimsenen kural: notebook bir daha CLI ile gönderilmeyecek. Kod değişiklikleri yalnızca veri setine gidecek ve koşular Kaggle arayüzünden *Save Version → Save & Run All* ile başlatılacak.
- transformers 5.x, `TrainingArguments`'tan `warmup_ratio` ve `group_by_length`'i kaldırdı (koşu 3). Yerlerine `warmup_steps=0.03` (1'in altındaki ondalık sayı oran anlamına gelir) ve `train_sampling_strategy="group_by_length"` kondu. Bir sonraki GPU koşusundan önce eğitim döngüsünün tamamı CPU'da küçük, rastgele bir Qwen3 modeliyle kontrol edildi: eğitim, değerlendirme, kaydetme, devam ettirme ve üretim.

**Koşu 5 (ilk gerçek eğitim).**
- Kaggle'daki veri yeniden oluşturma, yerel havuzu birebir üretti: 112.221 eğitim ve 1.133 doğrulama satırı, aynı 5 Aya ↔ HellaSwag-TR çıkarımıyla. Pilot alt kümesi: 2.000 örnek, ortalama 640 token.
- 5–30. adımlardaki kayıp: 3,37, 3,60, 3,72, 2,92, 3,17, 3,42. Gradyan normları 0,24–1,1. 30 adım boyunca **fp16'da NaN veya taşma yok**.
- **30. adımda bellek yetersizliği.** Koşu, 13,9 GB zaten kullanımdayken 1,9 GiB ayırmaya çalıştı.
  - Neden: Kaggle'ın "T4 x2" makinesinde iki GPU var ve betik `device_map={"": 0}` ile tek süreç olarak çalıştı. Trainer bu durumda mikro yığını `per_device_batch × n_gpu = 2` olarak ayarlıyor ama her şeyi GPU 0'da tutuyor. Dolgulanmış iki dizi, 144k'lık sözcük dağarcığı üzerinde fp32 logitler üretiyor; gradyanlarıyla birlikte bu 1,9 GiB'ı aştı.
- **İşlem hızı.** 32 örnekli (yaklaşık 20 bin token) optimizer adımı başına yaklaşık 80 s, yani **tek bir T4'te ≈ 250 token/s**. Kaydedilen `tokens_per_sec_est` (≈ 127) adım başına 16 örnek varsayıyordu ve 2 kat hatalıydı.
- `group_by_length` benzer uzunlukları bir araya getirdiği için adımlar 43–130 s sürdü.

**Değişiklikler (commit eb2650a).**
1. **Görünür tüm GPU'larda DDP.** Çok GPU'lu bir makinede düz `python` ile başlatılan `train_sft.py`, modeli bir kez indirir ve kendini `torchrun` altında yeniden başlatır. Her süreç modelin kendi 4-bit kopyasını tutar; DDP LoRA gradyanlarını eşitler. Beklenen hız yaklaşık 2 kat (≈ 500 token/s). Kaggle notebook'unun değişmesi gerekmedi.
2. **Logitler yalnızca eğitilen konumlarda.** Özel bir `compute_loss`, kaydırılmış etiketi -100 olmayan konumları `logits_to_keep` dizin tensörü olarak iletir. Çağrı yine DDP sarmalayıcısından geçer. Kayıp normalleştirmesi Trainer'ınkini birebir izler: toplam, küresel hedef token sayısına bölünür ve süreç sayısıyla çarpılır.
   - İstem ve sistem tokenları artık 144k genişliğinde fp32 logit satırı almıyor; bu, logit belleğinin büyük kısmını ortadan kaldırıyor.
   - CPU'da eğitim adımı ayrıca 2,6 kat hızlandı.
3. **Gerçek işlem hızı** Trainer'ın `num_input_tokens_seen` değerinden (dolgu olmayan tokenlar, tüm süreçler) gelir.

**Doğrulama (CPU, küçük rastgele Qwen3, gerçek tokenizer ve veri).**
- Yeni kayıp, aynı yığın üzerinde modelin kendi kaybına eşit (11,903725 ve 11,903725).
- Gradyan biriktirmeli dört optimizer adımı, standart Trainer ve yeni trainer için **birebir aynı kayıp eğrilerini** veriyor.
- 2 süreçli bir DDP koşusu (torchrun, gloo, WSL Ubuntu'da), mikro yığın başına 2 örnekli tek süreçle **aynı kayıp eğrisini** veriyor. Dolayısıyla süreçler ve biriktirme adımları arasındaki gradyan normalleştirmesi doğrudur.

**Sonraki adım.** Pilotu 2×T4'te yeniden çalıştırıp token/s, GPU başına en yüksek bellek, 120 adım boyunca fp16 kararlılığı, doğrulama kaybı ve örnek üretimleri ölçmek.

---

## 009 · 2×T4 üzerinde pilot koşu: kararlı ve yeterince hızlı, ancak üretimler bozuk
**Tarih:** 2026-12-11 · **Aşama:** Eğitim

**Koşu.** Kaggle "T4 x2", kod `eb2650a`, 2 süreçli DDP. 2.000 örnek, 32 örneklik 120 optimizer adımı (alt kümenin ≈ 1,9 epoch'u), LoRA r=16, öğrenme oranı 2e-4, kosinüs takvimi. Tam özet `docs/runs/pilot_summary.json` içinde.

**Sistem sonucu: başarılı.**
| | |
|---|---|
| İşlem hızı | **380 token/s** (1,83 saatte 2,50M dolgu olmayan token) → **10M token başına 7,3 saat** |
| En yüksek GPU belleği | GPU başına **9,96 GB** (OOM yok; ~5 GB pay) |
| fp16 kararlılığı | 120 adımda NaN/inf yok; gradyan normu 0,12–0,32 |
| Eğitim kaybı (asistan tokenları) | 1,66 (adım 5) → ~1,40 (adım 115–120) |
| Doğrulama kaybı (200 doğrulama sohbeti) | 1,478 (adım 60) → **1,465** (adım 120), perpleksite ≈ 4,3 |

İşlem hızı, 008'deki tek T4 koşusunun 2 katı değil 1,5 katı. İki süreç her adımda birbirini bekliyor ve uzunluğa göre gruplama iki sürece farklı uzunlukta yığınlar veriyor.

380 token/s ile:
- 72M tokenlık havuzun tamamı epoch başına ≈ 53 saat, yani yaklaşık 1,8 haftalık Kaggle kotası gerektirir;
- 20M tokenlık bir v0.1 alt kümesi ≈ 15 saat gerektirir, yani kaldığı yerden devamla iki adet 12 saatlik oturum.

**Kalite sonucu: henüz kullanılamaz.** Dört açgözlü örnek (`docs/runs/pilot_summary.json → samples`) üç sorun gösteriyor.
1. **Model durmuyor.** Hiçbir örnek `<|im_end|>` ile bitmedi. Her biri 256 yeni tokenın tamamını kullandı ve emoji, dengesiz tırnaklar ve biçimlendirme işaretlerine kaydı.
2. **Tutarlılık hızla bozuluyor.** Matematik cevabı 3/8'i 2/5 olarak okuyor ve LaTeX çöpüne dönüşüyor. Araç istemi `<tool_call>` tokenı olmadan bozuk, kaçış karakterli bir JSON üretiyor (`kargo_taktik`, `takimo/no`).
3. **Yanlış kimlik.** Model "Ben DeepSeek, … 2024 Temmuz itibarıyla güncel bilgilere sahibim … dosya yükleme özelliğim var … Ücretsizim" diye cevap veriyor. Bu, DeepSeek-V3'ün kendi tanıtımıdır.
   - "DeepSeek" dizesi eğitim havuzunun **hiçbir yerinde** geçmiyor (0 eşleşme). 112 bin ilk kullanıcı turundan yalnızca 41'i modelin kim olduğunu soruyor.
   - Dolayısıyla kimlik bizim SFT verimizden gelmiyor. Ya Bilge-9B-base'in ön eğitim verisinden ya da Marul'un DeepSeek ile üretilmiş üslubunun (004) DeepSeek personasını çağrıştırmasından geliyor. Aşağıdaki teşhisteki temel model üretimleri bu ikisini ayıracak.

**Kayıp ile örnekler neden çelişiyor.** Asistan tokenlarında 1,47'lik bir doğrulama kaybı, en azından yerel olarak akıcı açgözlü metin vermeliydi. Olası nedenler:
- **(a) fp16 sayısal hassasiyeti.** Bilge bf16 ile eğitildi ve 65.504'ün üzerindeki artık akış aktivasyonları fp16'da taşar. Autocast altındaki eğitim bunu atlatıp üretim bozulabilir.
- **(b) Yetersiz eğitim.** Yalnızca 2,5M token görüldü. Tur sonu ve araç çağrısı tokenları seyrek ve lm_head'deki `<tool_call>` satırları ortalama gömmede dondurulmuş.
- **(c) Üretimde eğitim/çıkarım uyumsuzluğu.**

**Teşhis kurulumu** (`scripts/diagnose_precision.py`, notebook `notebooks/kaggle_diag`). Pilot adaptörü ve temel model aynı 64 doğrulama sohbeti ve aynı 6 istem üzerinde, paralel olarak fp16 (GPU 0) ve fp32 (GPU 1) altında, ardından bf16 (T4'te öykünülmüş) altında çalıştırılıyor. Her koşu için kaydedilenler:
- doğrulama kaybı;
- cevabın gerçek sonunda `<|im_end|>`'in ortalama log-olasılığı ve top-1 oranı;
- her çözücü katmanında en büyük aktivasyon ve inf/nan sayısı;
- açgözlü örnekler ve her birinin durup durmadığı.

Sonuçların okunuşu:
- fp32 tutarlı, fp16 değil → neden hassasiyettir. Çözümler: kritik modüllerde fp32 veya bf16 destekli bir GPU.
- İkisi de bozuk → yetersiz eğitim veya biçim sorunu.
- Temel model zaten "DeepSeek" diyor → kimlik ön eğitimden geliyor ve her durumda bir kimlik SFT seti gerekiyor.

**Altyapı.** Yalnızca model erişim kısıtlı (gated); tüm eğitim ve değerlendirme veri setleri herkese açık. Tek seferlik bir `bilge-9b-mirror` notebook'u, HF token'ıyla Bilge-9B-base'i kendi Kaggle çıktısına kopyalıyor. Sonraki notebook'lar bu çıktıyı `kernel_sources` ile bağlıyor. Secret gerekmediği için CLI ile gönderilebiliyorlar.

---

## 010 · Teşhis: fp16 sorunsuz, DeepSeek kimliği temel modelde, tekrar cezasından şüpheleniliyor
**Tarih:** 2026-12-11 · **Aşama:** Teşhis

**Koşu 1.** `notebooks/kaggle_diag`, pilot adaptörü üzerinde `scripts/diagnose_precision.py`'yi çalıştırdı: 64 doğrulama sohbeti, 6 istem, her biri 200 açgözlü token. Ham sonuçlar `docs/runs/diag1/{fp16,fp32,bf16}.json` içinde.

| hassasiyet | varyant | doğrulama kaybı | cevap sonunda p(`<|im_end|>`), ortalama log-olasılık / top-1 | en yüksek aktivasyon (katman) | inf/nan | duran örnekler |
|---|---|---|---|---|---|---|
| fp16 | adaptör | 1,3234 | −0,389 / %94,4 | 32.416 (35) | 0 | 0 / 6 |
| fp32 | adaptör | 1,3232 | −0,389 / %93,3 | 32.401 (35) | 0 | 0 / 6 |
| bf16 (öykünülmüş, 32 sohbet) | adaptör | 1,4598* | −0,404 / %96,5 | 32.512 (35) | 0 | 0 / 6 |
| fp16 | temel | 1,5298 | −2,777 / %45,5 | 32.512 (35) | 0 | 0 / 6 |
| fp32 | temel | 1,5291 | −2,777 / %44,9 | 32.480 (35) | 0 | 0 / 6 |

\*bf16 farklı bir 32 sohbetlik alt küme üzerinde çalıştı; kaybı karşılaştırılabilir değildir.

**Bulgular.**
1. **Sorun fp16 değil.** fp16 ve fp32 kayıpta 4. ondalık basamağa kadar örtüşüyor ve aynı açgözlü metni veriyor. En büyük aktivasyon (≈ 32,4k, son katmanda) fp16 üst sınırının (65.504) yarısı. Bu pay yeterli, ancak daha uzun eğitimden sonra izlenmeli. Dolayısıyla T4'te fp16 eğitimi geçerlidir.
2. **SFT öğretmen zorlaması altında çalışıyor.** Adaptör aynı tokenlarda kaybı 1,53'ten 1,32'ye düşürüyor. Cevabın gerçek sonunda `<|im_end|>` olasılığı %6'dan (log-olasılık −2,78) %68'e (−0,39), top-1 oranı da %45'ten %94'e çıkıyor.
3. **Yine de hiçbir ayarda hiçbir açgözlü örnek durmadı.** Öğretmen zorlaması modelin bitirmek istediğini söylerken serbest üretim hiç bitmiyor. Bu, ağırlıklardan çok üretim ayarlarını işaret ediyor. Bilge'nin `generation_config.json` dosyası `repetition_penalty: 1.1` (`do_sample: true, temperature: 0.6, top_p: 0.9` ile birlikte) ayarlıyor ve `generate()` bu cezayı `do_sample=False` iken bile uyguluyor.
   - `<|im_end|>` her istemde, kullanıcı turundan sonra zaten geçiyor; bu yüzden logit'i cezalandırılıyor.
   - Cevabın kullandığı her token daha az olası hale geliyor. Bu, açgözlü çözümlemeyi nadir tokenlara itiyor; başıboş `\(^{1}\)` ve LaTeX çöpü buna uyuyor.
   - Koşu 2 bunu doğrudan sınıyor: ceza 1,0'a karşı 1,1.
4. **DeepSeek kimliği Bilge-9B-base'in kendisinden geliyor.** Adaptör olmadan temel model "Ben DeepSeek, … **深度求索** (Deep Seek) tarafından geliştirildim … **2024年7月27日** itibarıyla güncel bilgilere sahibim … dosya yükleme özelliği" diye cevap veriyor. Bu, kısmen Çince olan DeepSeek'in kendi tanıtımıdır.
5. **Temel model ChatML içinde akıl yürütme izleri üretiyor.** ChatML istemi verildiğinde temel model çoğu zaman üçüncü şahıs bir planla başlıyor: "Kullanıcı … istiyor. … Cevap verirken … dikkat etmeliyim". Bu, `<think>` etiketleri olmadan DeepSeek-R1 izlerinin üslubudur. Bulgu 4 ile birlikte bu, **Bilge-9B-base'in ön eğitim veya ara eğitim verisinin ChatML biçiminde DeepSeek ile üretilmiş sohbet ve akıl yürütme dökümleri içerdiğini** gösterir. Bu aynı zamanda temel modelin cevap sonlarında `<|im_end|>`'i neden zaten %45 top-1 ile verdiğini açıklar.
   - Sonuç: Her durumda bir **kimlik SFT seti** (ad, geliştirici, "Built with Bilge" / TÜBİTAK BİLGEM'in Bilge-9B modeline dayalı) gereklidir. Verimizde yalnızca 41 kimlik tarzı istem var; bu yüzden temel modelin önsel eğilimi baskın geliyor.
   - Bu, model kartında ve raporda belgelenmesi gereken, temel modele ait dikkate değer bir özelliktir.
6. **Altyapı: `kernel_sources` üzerinden yükleme yavaş.** 18 GB'lık safetensors'ın bağlanmış mirror çıktısından yüklenmesi süreç başına **2.430 s** sürdü (yaklaşık 7,5 MB/s). İki süreç eş zamanlı okuyor ve safetensors rastgele erişimli mmap ile okuyor. HF Hub'dan indirme yaklaşık 1 dakika sürmüştü. Koşu 2'de önce yerel diske sıralı kopyalama süresi ölçülecek.

---

## 011 · Kök neden: tekrar cezası. Araç tokenları ve kimlik için düzeltmeler; pilot 2
**Tarih:** 2026-12-11 · **Aşama:** Teşhis / Eğitim

**Teşhis koşusu 2** (`docs/runs/diag2/`). Aynı pilot adaptörü, fp16, 300 açgözlü token, `repetition_penalty` açıkça ayarlanmış. GPU 0'da 1,0, GPU 1'de 1,1 (Bilge'nin varsayılanı) kullanıldı.

| | ceza 1,1 | ceza 1,0 |
|---|---|---|
| adaptör: duran örnekler | 0 / 6 | **5 / 6** (104, 53, 81, 15 ve 3 token) |
| temel: duran örnekler | 0 / 6 | 3 / 6 |

Ceza 1,0 ile adaptörün cevapları doğru ve düzgün:
- **matematik:** "32 × 3 = 96, 96 ÷ 8 = 12 … 32 − 12 = 20 erkek öğrenci";
- **kontrol listesi:** temiz, 5 maddelik bir liste;
- **nehir sorusu:** "Kızılırmak" ve durma.

**Sonuç.** 009 ve 010'daki bozuk örneklerin nedeni, `repetition_penalty: 1.1` değerini `generate()`'in açgözlü çözümlemeye de uyguladığı Bilge `generation_config.json` dosyasıdır. İnce ayarlı ağırlıklarda sorun yoktu. Tüm üretim kodumuz artık açıkça `repetition_penalty=1.0, temperature=None, top_p=None` ayarlıyor. **Model kartı, kullanıcılara bu varsayılanı geçersiz kılmalarını söylemelidir.**

**Ceza 1,0 örneklerinde kalan sorunlar.**
1. **Araç çağrısı.** Adaptör `{"name": "kargo_takip", "arguments": {"takip_no": "123456789"}}` JSON'unu birebir doğru yazıyor, ancak `<tool_call>` / `</tool_call>` olmadan; ardından döngüye giriyor (`.\(^{n}\)`). embed_tokens ve lm_head'in iki etiket satırı ortalama ile başlatılmış ama **dondurulmuştu**. LoRA bunlara ulaşmıyor, bu yüzden logit'leri hiçbir zaman kazanacak şekilde eğitilmiyor.
2. **Kimlik.** Hem adaptör hem temel model ayrıntılı bir DeepSeek tanıtımı yapıyor: "128K bağlam uzunluğu … dosya yükleme (resim, txt, pdf, ppt, word, excel) … Ücretsiz … web arama (manuel olarak etkinleştirilmesi gerekiyor)". Bu, DeepSeek'in ürün tanıtımıdır; dolayısıyla Bilge'nin ön eğitimi sırasında ezberlenmiştir.
3. **Temel model sohbet biçimini sızdırıyor.** Bir cevaptan sonra kendi `user` / `assistant` turlarıyla ya da `</1user>` gibi etiketlerle devam ediyor. Bu, ön eğitim verisinde ChatML benzeri diyalog verisi olduğunu doğruluyor (010).

**Düzeltmeler (kod).**
- **Eğitilebilir araç tokenı satırları** (`bilgetr/tool_tokens.py`). İnce sarmalayıcılar, 6 ve 7 numaralı kimliklerin gömme satırlarını ve lm_head logit'lerini, ortalama satırla başlatılmış, her biri 2 × 4096 boyutunda iki eğitilebilir fp32 parametreyle değiştiriyor. Maliyetleri birkaç KB.
  - PEFT'in `trainable_token_indices` özelliği reddedildi: her ileri geçişte 144k × 4096'lık matrisin tamamını yeniden oluşturuyor ve yoğun gradyanları T4'te yaklaşık 4,7 GB ekler.
  - Satırlar her zaman hesaplama grafiğinde olduğu için `find_unused_parameters=False` ile DDP çalışmaya devam ediyor.
  - Adaptörle birlikte ve her kontrol noktasında (callback ile) `tool_tokens.safetensors` olarak kaydediliyor, `--resume` ile geri yükleniyor ve dışa aktarımda satır ataması ile birleştiriliyor.
  - Testler (`tests/test_tool_tokens.py`, 5 test): araç dışı logitler değişmiyor; araç logit'leri = gizli durum · satır; gradyanlar akıyor; küçük bir model `<tool_call>` üretmeyi öğreniyor (p > 0,5); kaydet/yükle/birleştir tam döngüsü.
  - Ayrıca uçtan uca test edildi: WSL'de 2 süreçli DDP artı kontrol noktası ve kaldığı yerden devam.
- **Kimlik seti** (`bilgetr/identity.py`): şablonlardan yazılmış 226 sohbet; bu nedenle lisans sorunu yok ve modelce üretilmiş metin içermiyor. 194'ü Türkçe, 32'si İngilizce; 14 niyeti kapsıyor:
  - kim olduğu ve kimin geliştirdiği; temel model; DeepSeek/ChatGPT/… olmadığı;
  - araç verilmedikçe internet erişimi olmadığı; yalnızca metin; bilgi kesim tarihi; insan olmadığı; hata yapabileceği; diller; araç kullanımı.
  - Geliştirici tarafından TÜBİTAK BİLGEM'in açık Bilge-9B modelinden ince ayarla elde edildiğini ("Bilge ile geliştirilmiştir") ve TÜBİTAK BİLGEM tarafından yapılmadığını açıkça söylüyorlar.
  - Ad ve geliştirici parametre (nihai ad seçilene kadar yer tutucular *Lale* / *Lale Lab*).
  - `build_sft_data.py` seti varsayılan olarak ekliyor (`--no-identity` ile çıkarılır) ve `train_sft.py --keep-sources identity` örnekleme sırasında seti tam olarak tutuyor.
- Yeniden oluşturma ve kontaminasyon temizliğinden sonra yeni havuz: **112.445 eğitim / 1.135 doğrulama** (kimlik 224 / 2; aynı 5 Aya ↔ HellaSwag çıkarımı).

**Altyapı.**
- Bağlanmış mirror'ın yerel diske sıralı kopyalanması **131 s** sürüyor ve model ardından **78 s**'de yükleniyor. Bağlantı üzerinden yükleme 2.430 s sürmüştü.
- `scripts/kaggle_job.py` yeniden üretilebilir iş notebook'ları yazıyor: mirror bağlama, yerel kopya, `%%bash` adımları. Bunları secret olmadan ve tıklama gerektirmeden CLI ile gönderiyor.

**Pilot 2 (çalışıyor).** Pilot 1 ile aynı bütçe (2.000 örnek + 224 kimlik, 120 adım, 2×T4), eğitilebilir araç satırları ve 1,0 ceza ile. Ardından genel bir teşhis (64 doğrulama sohbeti) ve bir araç teşhisi (araç çağrısı başlangıçlarında p(`<tool_call>`)'ı ölçen 40 tool10k doğrulama sohbeti) geliyor.

---

## 012 · İki dilli dokümantasyon sistemi ve model adı: Sezgi
**Tarih:** 2026-12-11 · **Aşama:** Dokümantasyon / Adlandırma

**Soru.** Proje, sonunda istenen her çıktı (model kartı, teknik rapor, makale, Türkçe rapor) yalnızca kayıtlardan yazılabilecek şekilde nasıl kayıt altına alınmalı? Modelin adı ne olacak?

**Karar 1: dokümantasyon sistemi** ([docs/README.md](../README.md)).
- İngilizce araştırma günlüğü asıl kayıt olarak kalıyor. Aynı kayıt numaraları ve tarihlerle tam Türkçe sürüm bu dosyada tutuluyor; 001–011 arası kayıtlar çevrildi. Bundan sonra ikisi aynı commit'te güncelleniyor.
- [experiments.csv](../experiments.csv) her koşuyu (veri oluşturma, eğitim, teşhis, değerlendirme) tarih, durum, günlük kaydı, commit, platform, yapılandırma, veri, temel metrikler ve çıktı yollarıyla kaydediyor. Koşu 1–4'ün commit'i kayıtlı olmadığından tahmin edilmek yerine boş bırakıldı.
- [report/OUTLINE.md](../report/OUTLINE.md) teknik rapor ve makalenin iskeleti. Her bölümü günlük kayıtlarına bağlıyor, planlanan tablo ve şekilleri listeliyor ve bir **bulgu defteri** (F01–F11) tutuyor: atıf yapılabilir her iddia, iki dilde, kanıtı ve durumuyla.
- [GLOSSARY.md](../GLOSSARY.md), iki sürümün tutarlı kalması için İngilizce–Türkçe terim çiftlerini sabitliyor.
- Test paketinin de çalıştırdığı (`tests/test_docs.py`) `scripts/check_docs.py`; iki günlüğün aynı kayıtlara ve tarihlere sahip olduğunu, her dizin bağlantısının başlık çapasıyla eşleştiğini ve kayıt tablosundaki her satırın var olan bir kayda ve var olan çıktılara işaret ettiğini kontrol ediyor. İlk çalıştırmasında İngilizce günlükte 010 numaralı kayda giden bozuk bir dizin bağlantısı buldu; düzeltildi.

**Karar 2: ad.** Proje sahibi **Sezgi** adını seçti.
- Temel modelin adıyla (*bilge*) anlamca eşleşiyor ama onu tekrar kullanmıyor; böylece asistan resmî bir BİLGEM sürümü sanılmıyor.
- *i* ile bittiği için kimlik şablonlarındaki ve Marul persona değişimindeki Türkçe ekler ('yim, 'yi, 'ye, 'nin) değişiklik gerekmeden doğru çıkıyor.
- Hugging Face'te bu adla bir model veya veri seti bulunamadı (Hub araması, 2026-12-11); web aramasında da bu adda bir dil modeli ürünü çıkmadı. Marka araştırması (TÜRKPATENT) yapılmadı.
- Bilge adlandırma politikasına uygun yayın adı (001: önce kendi ad veya marka, "Bilge" ikinci sırada): **`Sezgi-Bilge-9B-Instruct-TR`**.
- `build_sft_data.py` artık varsayılan olarak `--assistant-name Sezgi` kullanıyor. Pilot 2 hâlâ yer tutucu *Lale* adıyla eğitiliyor; ad veriye bir sonraki yeniden oluşturmada giriyor.

**Açık sorular.**
- Kimlik setinde ("… tarafından geliştirildim") ve Marul `org-name` değişiminde kullanılacak geliştirici adı. Proje sahibi karar verene kadar yer tutucu *Lale Lab* kalıyor.

---

## 013 · Geliştirici adı: Abdullah Doğan ve Marul kurum bağlamları
**Tarih:** 2026-12-11 · **Aşama:** Veri / Adlandırma

**Karar.** Bir şirketi olmayan proje sahibi, geliştirici olarak kendi adını seçti: kimlik seti, Sezgi'nin TÜBİTAK BİLGEM'in Bilge-9B modelinden **Abdullah Doğan** tarafından geliştirildiğini söylüyor; Marul persona değişimi de "Marul AI" yerine aynı adı kullanıyor. İkisi de artık `build_sft_data.py`'nin varsayılanı (`--developer`, `--org-name`).

**Sorun.** "Marul AI", Marul'un sistem ve kullanıcı turlarında yaklaşık 50 bin kez geçiyor. Bir kişi adı bunların çoğunda doğru okunuyor ("… tarafından geliştirildin", "…'ın Türkçe yapay zeka asistanı", "… geliştirdi."); ancak bazı bağlamlar ürünleri olan bir şirketi anlatıyor: "Marul AI'ın web sitesinde ve mobil uygulamasında hizmet veren …" (1.018), "Marul AI uygulamasını telefondan kullanıyor" / Android uygulaması (729), `marulai.com.tr` ve Play Store (195), "Marul AI'ı kim kurdu" / kurucu (83). Bir kişi adıyla bunlar yanlış bilgi öğretirdi (geliştiricinin adına bir uygulama veya web sitesi). İki ifade ise yalnızca bir kuruma uyuyor: "Marul AI'da geliştirildin" (1.044) ve "Marul AI ekibi seni …" (1.075).

**Yöntem.**
- Yeni atma kuralı `org_product_context`: sistem veya kullanıcı turunda Marul AI'ın web sitesinden, mobil veya Android uygulamasından, `marulai.com`'dan, Play Store'dan ya da kurucusundan söz eden her Marul satırı çıkarılıyor.
- Genel değişimden önce yeniden yazımlar: "Marul AI'da geliştiril…" → "{geliştirici} tarafından geliştiril…", "Marul AI ekibi seni" → "{geliştirici} seni".
- Ardından değiştirilmiş bağlamlar listelenip okundu: sık geçen tüm biçimler dilbilgisi açısından doğru ("Abdullah Doğan tarafından geliştirildin", "Abdullah Doğan'ın Türkçe yapay zeka asistanı", "Abdullah Doğan seni Türkçe konuşan insanlara …", "Abdullah Doğan geliştirdi.").

**Sonuç.** Kontaminasyon temizliği öncesinde Marul: 99.847 ham → **92.060 tutulan** (asistan kimliği 2.332; sistem isteminde yanlış model bilgisi 3.632; **kurum ürün bağlamı 1.817**; sahte Marul araç sonuçları 6). Havuzun tamamı v0.1 koşusundan önce bu kurallar, Sezgi adı ve yeni geliştirici adıyla yeniden oluşturulacak; yeniden oluşturma experiments.csv'ye kaydedilecek.

**Not.** Geliştiricinin gerçek adı modelin cevaplarında ve model kartında yer alacak. Bu, proje sahibinin açık tercihidir.

---

## 014 · Pilot 2: araç etiketleri, kimlik ve durma düzeldi
**Tarih:** 2026-12-12 · **Aşama:** Eğitim / Değerlendirme

**Koşu (P02).** Kaggle "T4 x2", kod `f549b36`, 2 süreçli DDP; CLI iş üreticisiyle başlatıldı (secret gerekmedi). Bütçe pilot 1 ile aynı: örneklenen 2.000 örnek artı 224 kimlik sohbetinin tamamı (2.224), 32 örneklik 120 optimizer adımı, LoRA r=16, öğrenme oranı 2e-4. Yenilikler: eğitilebilir `<tool_call>`/`</tool_call>` satırları (011), kimlik seti (yer tutucu ad *Lale*, geliştirici *Lale Lab*), `repetition_penalty=1.0` ile üretim. Ardından eğitilen adaptör üzerinde iki teşhis: genel (64 doğrulama sohbeti, adaptör ve temel model) ve araç (40 tool10k doğrulama sohbeti). Ham çıktılar: `docs/runs/pilot2/`.

**Sistem.**
| | Pilot 1 (P01) | Pilot 2 (P02) |
|---|---|---|
| İşlem hızı | 380 token/s | **330 token/s** (10M token başına 8,4 saat) |
| En yüksek GPU belleği | 9,96 GB | **10,8 GB** |
| Eğitim kaybı, son adımlar | ~1,40 | ~1,37 |
| Doğrulama kaybı (200 doğrulama) | 1,465 | 1,498 |
| fp16 | NaN/inf yok | NaN/inf yok; en yüksek aktivasyon 32.463 (katman 35), öncekiyle aynı |

- Doğrulama kaybı iki pilot arasında karşılaştırılabilir değil: havuz yeniden oluşturuldu (kimlik satırları eklendi, bölünme değişti) ve 64 sohbetlik teşhis alt kümesinde temel modelin kaybı da 1,53'ten 1,77'ye kaydı.
- İşlem hızı %13 düştü, bellek 0,8 GB arttı. Henüz ayrıştırılmamış olası nedenler: ortalamada daha kısa örnekler (640 yerine 588 token; kimlik sohbetleri kısa, bu yüzden adım başına sabit maliyetlerin payı artıyor) ve tutulan konumların logit'lerinin bir kopyasına yazan araç satırı başlık sarmalayıcısı. 330 token/s ile 20M tokenlık bir v0.1 ≈ 17 saat sürer.

**Öğretmen zorlamalı metrikler** (fp16, ceza 1,0).
| Set | Varyant | Kayıp | `<|im_end|>` top-1 (ortalama log-olasılık) | Çağrı başlangıçlarında `<tool_call>` top-1 (ortalama log-olasılık) |
|---|---|---|---|---|
| genel, 64 doğrulama sohbeti | temel | 1,7746 | %39,6 (−2,648) | %25,0 (−2,686), n=12 |
| genel, 64 doğrulama sohbeti | **adaptör** | **1,6066** | **%92,9** (−0,453) | **%91,7** (−0,548), n=12 |
| tool10k, 40 doğrulama sohbeti | **adaptör** | **0,3763** | **%97,5** (−0,264) | **%92,2** (−0,492), n=103 |

**Üretimler (açgözlü, ceza 1,0, 6 istem).** Adaptör **6/6** örnekte duruyor (kısa cevaplarda 3–27 yeni token); temel model 2/6'da duruyor.
- **Araç çağrısı:** `<tool_call>{"name": "kargo_takip", "arguments": {"takip_no": "123456789"}}</tool_call><|im_end|>`. Bu, hedef biçimin birebir aynısı ve ardından temiz bir durma. Pilot 1'de aynı istem etiketsiz doğru JSON verip döngüye giriyordu.
- **Kimlik:** "Merhaba! Ben Lale, Türkçe konuşan bir yapay zeka asistanıyım. … Bilge-9B tabanlı bir modelim; beni Lale Lab geliştirdi." Temel model aynı istemde: "Ben DeepSeek, DeepSeek şirketi tarafından geliştirilmiş …" ve 128K / dosya yükleme / web arama ürün tanıtımı. 226 şablon sohbet, ön eğitimden gelen kimliği değiştirmeye yetti.
- **Matematik** (20 erkek), **kontrol listesi** (5 madde) ve **nehir** ("1.355 km uzunluğundaki Kızılırmak") doğru ve duruyor.
- **Temel model araç isteminde:** çağrı JSON'unu ve `</tool_call>`'ı yazıyor ama açılış etiketini yazmıyor, ardından çağrıyı ve kapanış etiketlerini tekrarlıyor. Bu, ön eğitim verisinde araç çağrısı dökümleri olduğuna (010) ve eğitilmemiş `<tool_call>` satırının (002) hiçbir zaman kazanamadığına dair ek bir işaret.

**Bulunan sorun: bir kimlik cevabında yanlış anlatıcı.** "Seni kim geliştirdi? Hangi modele dayanıyorsun?" sorusuna adaptör "… Bilge-9B modelini kullandım; üzerine ince ayar yaparak asistan hâline getirdim" diye geliştiricinin ağzından cevap verdi. Nedeni bizim şablonumuzdu: bir cevapta "Bilge-9B modelini **kullandım**" yazıyordu. Model birinci tekil şahıs fiilini kopyalayıp sürdürdü. `bilgetr/identity.py` içinde düzeltildi ("Temelimde … Bilge-9B modeli var"). Tüm şablonlarda geliştiriciye ait birinci şahıs fiilleri (kullandım, getirdim, eğittim, yaptım) için yapılan taramada başka örnek çıkmadı. Ayrıca tek kişilik bir geliştiriciye uygun bir cevap eklendi ("bağımsız ve açık bir proje olarak … BİLGEM'in resmî bir ürünü değil").

**Sonuç.** Pilot 1'in üç sorunu da pilot ölçeğinde çözüldü: bozuk çıktı (tekrar cezası), eksik araç etiketleri (eğitilebilir satırlar) ve DeepSeek kimliği (kimlik seti). Tarif v0.1 koşusuna hazır.

**Sonraki adımlar.**
- Havuzu *Sezgi* adı, *Abdullah Doğan* geliştirici adı (012–013) ve düzeltilmiş şablonla yeniden oluşturmak.
- v0.1: yaklaşık 20M token (330 token/s ile ≈ 17 saat), iki Kaggle oturumunda. Oturum 1'in kontrol noktası oturum 2'ye ulaşmalı: oturum 2, oturum 1'in çıktısını kernel kaynağı olarak bağlayıp kaldığı yerden devam edecek.
- Yayından önce: kıyaslama testleri (ARC-TR, GSM8K-TR, HellaSwag-TR, PIQA-TR) ve uydurulmuş argümanları da sayan bir araç çağırma değerlendirmesi.

## 015 · Havuz Sezgi için yeniden derlendi (D04); v0.1 tek ve zaman bütçeli oturum olarak planlandı
**Tarih:** 2026-12-12 · **Aşama:** Veri / Eğitim

**Soru.** Havuz yayın adı ve geliştirici için hazır mı, ve bilgisayar başında kimse yokken v0.1'i Kaggle kotasına nasıl sığdırırız?

**Veri (D04).** `build_sft_data.py` yeni varsayılanlarla çalıştırıldı: asistan *Sezgi*, geliştirici ve kurum *Abdullah Doğan*, 013 numaralı kayıttaki Marul kurum kuralları ve 014 numaralı kayıtta düzeltilen kimlik şablonu.
| | D03 (pilot 2) | **D04** |
|---|---|---|
| Tutulan Marul | 93.635 | **91.822** (−1.817 şirket/ürün bağlamı) |
| Marul çok turlu / araçlı / araç çağrılı | 80.086 / 16.317 / 12.495 | 78.526 / 16.068 / 12.317 |
| Kimlik sohbeti | 226 | 226 (geliştirici cevabı düzeltildi) |
| Eğitim / doğrulama | 112.450 / 1.135 | **110.655 / 1.117** |
| Kontaminasyon temizliği sonrası | 112.445 | **110.650** (önceki gibi 5 Aya satırı HellaSwag-TR ile örtüşüyor) |

`train.jsonl` üzerinde ad sızıntısı denetimi yapıldı. *Sezgi* 49.845 satırda, *Abdullah Doğan* 44.169 satırda geçiyor; bunların çoğu yeniden yazılmış Marul sistem istemleri. Kalan *Marul* eşleşmeleri (177 satır) sebze adı ya da "Marul Fuar Merkezi" gibi kurgusal işletmeler. *DeepSeek* (35 satır) yalnızca DeepSeek ile bağı reddeden kimlik cevaplarında geçiyor. *Lale* ise çiçek ya da kurgusal karakter. İki yeni geliştirici cevabı da veride mevcut.

**Kaydedilen hata.** İlk yerel kontaminasyon temizliği `PermissionError [WinError 32]` ile durdu. Windows'ta başka bir işlem `train.jsonl`'i okurken dosya yeniden adlandırılamaz; aynı anda kendi sızıntı taramamız da dosyayı okuyordu. Komut zinciri `;` ile kurulduğu için kabuk yine de 0 çıkış kodu bildirdi. Dosyayı başka hiçbir işlem okumazken yapılan yeniden çalıştırma yukarıdaki sonucu verdi. Kaggle (Linux) kendi kopyasını derlediği için bu hatadan etkilenmiyor. Ders: yalnızca çıkış koduna değil, kontaminasyon temizliği günlüğüne de bakılmalı.

**Plan değişikliği: iki yerine tek oturum.** 014 numaralı kayıt iki oturumda yaklaşık 20M token (≈17 sa) planlamıştı; 2. oturum, 1. oturumun kayıt noktasını bağlayacaktı. Üç olgu planı değiştirdi:
- haftalık GPU kotasından 23 sa kaldı ve değerlendirme için de GPU süresi gerekiyor;
- 1. oturum bittiğinde 2. oturumu başlatacak kimse bilgisayar başında olmayacak;
- oturumlar arası devam yolu henüz test edilmedi; bir hata tam bir oturumu boşa harcar.

Bu yüzden v0.1 tek oturum olacak: 20.480 örneklem ve 226 kimlik sohbetinin tamamı, **640 optimizasyon adımı** (adım başına 32 dizi). Pilot 2 hızında (adım başına ≈18,8 bin token, adım başına 53,9 sn) bu, **≈9,6 sa'te ≈12M token** eder; buna her 80 adımda yapılan değerlendirmelerin toplam ≈16 dakikası eklenir. Bu, pilot 2'nin 5,3 katı veri ve havuzun ≈%18'i.

**Güvenlik: zaman bütçesi.** Kaggle bir oturumu 12 saatte sonlandırır ve sonlandırılan bir iş adaptörünü kaybedebilir. `train_sft.py`'ye `--time-budget-hours` seçeneği (`TimeBudgetCallback`) eklendi: bütçe dolunca eğitim durur ve kaydeder. Durma kararı DDP süreçleri arasında all-reduce ile ortaklaştırılıyor; çünkü tek başına duran bir süreç diğerini kilitler. v0.1 için 10,25 sa kullanılıyor. Hız ölçülenden düşük kalırsa eğitim erken biter; adaptör kaydedilmiş olur ama öğrenme oranı tam sönümlenmemiş olur. Durulan adım `summary.json`'a yazılır (`stopped_by_time_budget_at_step`). Birim denetimi geçti: bütçe içinde durma yok, bütçe aşılınca durma ve kaydetme var. Optimizer durumunu da içeren son kayıt noktası saklanıyor; böylece sonraki bir koşu kaldığı yerden devam edebilir.

**Karar.** V01, `sezgi-v01` Kaggle işi olarak başlatılacak (`python scripts/kaggle_job.py v01 --push`); ardından genel ve araç çağrısı doğrulama verisi üzerinde pilot 2 teşhisi çalışacak.

**Açık sorular.**
- ≈12M token v0.1 kalitesi için yeterli mi, yoksa v0.2 kayıt noktasından devam mı edecek?
- 330 tok/sn hızı 10 kat uzun bir koşuda korunuyor mu?

## 016 · v0.1 sonuçları; ayıklanacak tekrar yok; başka Bilge-9B sohbet modelleri var
**Tarih:** 2026-12-12 · **Aşama:** Eğitim / Veri / İlgili çalışmalar

**Soru.** v0.1 pilot 2'ye göre ilerledi mi, v0.2'yi kısaltmak için havuz küçültülebilir mi ve Sezgi diğer Bilge-9B türevleri arasında nerede duruyor?

**Koşu (V01).** Kaggle 2×T4, kod `65228ff`, iş `sezgi-v01`. Ham çıktılar: `docs/runs/v01/`.
| | Pilot 2 (P02) | **v0.1 (V01)** |
|---|---|---|
| Optimizasyon adımı | 120 | 640 adımın **584**'ü (zaman bütçesi) |
| Görülen token | 2,25M | **11,93M** |
| Eğitim süresi | 1,9 sa | 10,27 sa |
| Hız / en yüksek GPU belleği | 330 tok/sn / 10,8 GB | 323 tok/sn / 10,88 GB |

Zaman bütçesi eğitimi 584. adımda durdurdu; örneklenen 20.703 sohbetin yaklaşık %90'ı (≈18.700) görüldü. 015 numaralı kayıttaki plan fazla iyimserdi: pilot 2'nin sohbet başına 588 token ortalaması kullanılmıştı, oysa D04 örnekleminin ortalaması 633 ve bu nedenle bir adım daha uzun sürüyor. Öğrenme oranı durma anında 4,7e-6'ya (tepe değerin %2,4'ü) inmişti. Adaptör ve optimizer durumunu içeren kayıt noktası kaydedildi.

**Doğrulama kaybı (200 doğrulama sohbeti).** 1,4745 (80. adım), 1,4398, 1,4133, 1,3906, 1,3771, 1,3693, 1,3661 (560. adım), **1,3654** (son). Her ölçümde düştü. Sondaki yataylaşma, öğrenme oranının sönümlendiği ana denk geliyor; dolayısıyla daha çok verinin işe yaramayacağını göstermez.

**Doğru cevap verilerek yapılan teşhis (teacher forcing).** D04'ün doğrulama bölümü yeni olduğu için iki koşu farklı sohbetlerde ölçüldü. Mutlak değerler koşular arasında karşılaştırılamaz; referans, aynı sohbetlerdeki temel modeldir.
| Küme | Ölçüt | P02 temel → adaptör | **V01 temel → adaptör** |
|---|---|---|---|
| genel (64) | kayıp | 1,7746 → 1,6066 (−%9,5) | **1,6164 → 1,3251 (−%18,0)** |
| genel (64) | `<|im_end|>` top-1 | %39,6 → %92,9 | %44,3 → %92,2 (n=167) |
| genel (64) | `<tool_call>` top-1 | %25,0 → %91,7 (n=12) | %65,0 → %95,0 (n=20) |
| tool10k (40) | `<tool_call>` top-1, adaptör | %92,2 (n=103) | **%100** (n=88) |
| tool10k (40) | `<|im_end|>` top-1, adaptör | %97,5 (n=40) | **%80,0** (n=40) |

**Üretimler (açgözlü, ceza 1,0, 6 istem).** 6/6 duruyor. Araç çağrısı birebir doğru, kimlik Sezgi / Abdullah Doğan, geliştirici cevabı doğru ağızdan (014 numaralı kayıttaki düzeltme işe yaradı); matematik, kontrol listesi ve nehir cevapları doğru. Altı istem yalnızca bir duman testidir, kalite ölçümü değildir.

**Olumsuz bulgu.** tool10k üzerinde tur sonu tokenı 40 durumun 32'sinde ilk tahmin; pilot 2'de bu 39'du. Kümeler farklı ve küçük olduğu için bu fark gürültü olabilir ya da model son çağrıdan sonra bir çağrı daha eklemeye eğilimli olabilir. Araç çağırma değerlendirmesi fazladan çağrıları saymalıdır.

**Tekrarlar: varsayımımız yanlıştı.** Marul'da neredeyse kopya sohbetler olduğunu ve bunları atmanın v0.2'yi kısaltacağını varsaymıştık. `scripts/measure_duplicates.py` 110.650 sohbetin tamamını karşılaştırdı (sistem turları hariç; 5'li kelime dizileri, MinHash LSH, adaylarda kesin Jaccard). **Önceki bir satıra benzerliği ≥ 0,7 olan hiçbir Marul, EuroMultiSynth ya da Tool10k satırı bulunmadı.** ≥ 0,8 düzeyinde 203 satır var: 72 Aya ve 131 kimlik (bilerek tekrarlı). Ölçüm, farklı sözcüklerle yazılmış aynı kalıpları yakalamaz. Karar: veriye dokunulmuyor.

**İlgili çalışmalar (Hugging Face, 2026-12-12'de bakıldı; yalnızca model kartları, hiçbir model çalıştırılmadı).**
| Model | Eğitim (kendi kartına göre) | Araç çağırma |
|---|---|---|
| merterbak/Mert-Bilge-9B-Instruct-TR | 122.094 sohbet, ≈53M token, 44.629'u Marul | araçlı sohbetler çıkarılmış |
| OrkhonAI/Tigin-9B-Instruct | tüm parametreler, 64.149 sohbet | okunan kısımda görülmedi |
| AlperKTS/KTS-Bilge-9B-Sohbet | QLoRA ≈28 bin örnek + DPO ≈3,4 bin çift | belirtilmemiş |
| tekneenes/RaceOfTech-Bilge-9B-Instruct-v1 | QLoRA r=64, 29.164 örnek, 13,9M token, kod ağırlıklı | okunan kısımda görülmedi |
| aydndglr/aydn-Bilge-9B-Instruct-TR | QLoRA, 13.726 örnek | eğitilmediği belirtilmiş |
| salihyesil59/Kagan-Bilge-9B | LoRA r=64, 7.466 sohbet, Türkçe akıl yürütme | var |

İddialarımız açısından sonuçları:
- Sezgi, Bilge-9B üzerindeki ilk açık sohbet modeli **değildir**.
- `repetition_penalty: 1.1` sorununu (F07) Tigin, KTS, RaceOfTech ve Kağan da yayımlamış. Biz bağımsız bulduk, ancak öncelik iddia etmiyoruz.
- Tigin'in kartı da kimlik cevaplarında yabancı adlardan söz ediyor. F06, temel model üzerindeki kendi ölçümümüz olarak kalıyor.
- Okunan kartların hiçbirinde bu modellerin yan yana, geniş bir karşılaştırması yok. Türkçe araç çağırma benchmark'ı da görülmedi; "ilk" iddiasından önce düzgün bir literatür taraması gerekiyor.

**Kararlar.**
- Sezgi v0.1 ve v0.2 düşünmeyen model olarak kalacak. Düşünen sürüm ileride ayrı bir model olabilir.
- Eğitim Kaggle'da kalıyor. Değerlendirme Colab'de yapılacak, yedek seçenek Kaggle; karşılaştırılan bütün modeller aynı ortamda ve aynı ayarlarla çalıştırılacak.
- Kaliteyi etkilemeyen hızlandırmalara bu sonuçlardan sonra karar verilecek. Oturumlar arası devam etme test edilmeden v0.2 başlatılmayacak.

**Açık sorular.**
- v0.1, Türkçe benchmark'larda ve araç çağırmada temel modele ve yukarıdaki modellere göre nasıl?
- tool10k üzerindeki daha düşük tur sonu oranı gerçek mi?

## 017 · Temel model, Sezgi ve diğer Bilge-9B modelleri için değerlendirme düzeneği
**Tarih:** 2026-12-12 · **Aşama:** Değerlendirme

**Soru.** Her an kapanabilecek oturumlarda Sezgi'yi temel modelle ve diğer türevlerle nasıl adil karşılaştırırız?

**Yöntem.** `bilgetr/evalsuite.py` (testler ve puanlama), `scripts/evaluate.py` (çalıştırıcı), `notebooks/colab_eval.ipynb` (Colab), `scripts/make_colab_bundle.py` (kod, adaptör ve veriyi içeren özel yükleme paketi).
| Test | Soru | Puanlama |
|---|---|---|
| ARC-Challenge-TR | 1.172 | seçenek harfleri arasında en yüksek sonraki token logiti |
| HellaSwag-TR | 1.554 | aynı |
| PIQA-TR (doğrulama) | 1.838 | aynı |
| GSM8K-TR (test) | 1.319 | açgözlü üretim, "Cevap:" sonrasındaki sayı, yoksa son sayı |
| tools (Tool10k doğrulama) | 40 | birebir ad ve argüman, fazladan çağrı, geçerli JSON, durma |

- **Aynı koşullar:** çift kuantizasyonlu 4-bit NF4, fp16 hesaplama, açgözlü çözümleme, tekrar cezası 1,0, örneksiz (zero-shot) istem, aynı sorular ve sabit kütüphane sürümleri. Sohbet şablonu yayımlayan model, varsayılan sistem istemi dahil kendi şablonuyla çalıştırılır; temel model ve Sezgi bizim sade ChatML biçimimizi kullanır.
- **Kaldığı yerden sürme:** cevaplar her grupta dosyaya eklenir, biten sorular atlanır. Farklı ayarlarla yeniden başlatma reddedilir.
- **Kayıt:** model sürümü, adaptör özeti (hash), GPU ve kütüphane sürümleri sonuçlarla birlikte saklanır; %95 Wilson aralıkları verilir.

**Sınırlar.**
- Araç soruları, Sezgi'nin eğitildiği bir setten geliyor. Sezgi için dağılım içidir ve diğer modellere karşı bir iddiayı desteklemez; bağımsız bir Türkçe araç çağırma seti hâlâ gerekli.
- İstemler örneksiz sohbet istemleri olduğu için puanlar, başka yerlerde yayımlanan örnekli (few-shot) puanlarla karşılaştırılamaz. Bu biçim temel modelin aleyhinedir.
- 4-bit puanlar BF16 puanlarından farklı olabilir.

**Denetimler.** Sayı ayrıştırma ve araç puanlaması için 11 birim testi. Küçük, rastgele bir modelle CPU'da yapılan uçtan uca koşu şunları kapsadı: bütün testler, araç tokenı satırları olan bir adaptör, yayımlanmış bir şablon, yarım yazılmış satırdan sonra sürdürme ve değişen ayarların reddi.

**Bulunan ve düzeltilen hata.** Model `<tool_call>` içine geçerli ama nesne olmayan bir JSON (örneğin liste) yazdığında `parse_tool_calls` çöküyordu. Artık geçersiz çağrı sayılıyor.

**Sonraki adım.** Sezgi v0.1, temel model ve Mert-Bilge için test başına 8 soruluk kısa bir Colab koşusu. Yalnızca bellek, hız ve çıktı biçimi denetlenecek; 8 soru kalite hakkında bir şey söylemez. Tam koşunun boyutu ölçülen hıza göre belirlenecek.

**İlk Colab denemesi (aynı gün).** Yalnızca Mert-Bilge çalıştı. Sezgi ve temel model yüklenemeden `401 gated repo` hatasıyla durdu: Bilge-9B-base, giriş yapılmış bir Hugging Face hesabı istiyor ve not defterinde giriş adımı yoktu. Eğitim işlerimiz Kaggle'daki bir kopyayı okuduğu için bu sorunla hiç karşılaşmamıştı. İlk tahminimiz, yani tek parça 18 GB'lık dosya için belleğin yetmemesi, sebep olarak yanlıştı; bu dosyanın ücretsiz Colab'de yüklenip yüklenmediği henüz denenmedi. Düzeltmeler: token Colab'in gizli anahtarlarından okunuyor ve erişim baştan denetleniyor, bir model başarısız olursa not defteri duruyor, günlükler Drive'da tutuluyor, model sürümü sabitlenip kaydediliyor. Mert-Bilge ücretsiz T4'te yüklendi ve çalıştı (GSM8K-TR: 8 soru yaklaşık 14 sn). Araç testindeki 0/8 sonucu kısmen biçimden kaynaklanıyor: çoğu kez doğru aracı adlandırdı, ancak `<tool_call>` etiketleri yerine düz JSON bloğu kullandı. Tam koşu, araç seçimini ve çıktı biçimini ayrı puanlamalıdır.

## 018 · Kısa Colab denemesi: düzenek çalışıyor; Tool10k referanslarında uydurma argümanlar var
**Tarih:** 2026-12-12 · **Aşama:** Değerlendirme / Veri

**Koşu (E01).** Ücretsiz Colab T4, test başına 8 soru, 017 numaralı kayıttaki ayarlar. Ham çıktılar ve günlükler: `docs/runs/colab_smoke/`.
| 8 soruda doğru | Temel | Sezgi v0.1 | Mert-Bilge |
|---|---|---|---|
| ARC-TR | 5 | 6 | 4 |
| HellaSwag-TR | 3 | 4 | 4 |
| PIQA-TR | 8 | 8 | 7 |
| GSM8K-TR | 6 | 6 | 5 |
| araç (birebir) | 0 | 0 | 0 |

Sekiz soru modelleri sıralayamaz; güven aralıkları neredeyse tamamen örtüşüyor. Koşunun gösterdikleri:
- Tek parça 18 GB'lık dosya ücretsiz Colab'de yükleniyor (indirmeyle birlikte 639 sn, önbellekten 83 sn). En yüksek GPU belleği: temel model 9,2 GB, Sezgi 10,4 GB.
- GSM8K-TR soru başına Sezgi'de 2,5 sn, temel modelde 8,3 sn sürüyor; çünkü durmayan tek bir cevap bütün grubu token sınırına kadar bekletiyor.

**Bulgu: araç testi bu hâliyle geçerli değil.** Birebir eşleşme bütün modellerde 0/8 çıktığı için cevaplar okundu. Sezgi doğru biçimi kullandı ve 8 cevabın 7'sinde durdu; ancak referanslar çoğu kez kullanıcının hiç vermediği değerleri istiyor. Örneğin "JSON verisine kaçış karakterlerini ekleyin" isteğinde veri yok, referans ise uydurma bir kişi ("John, 30") kullanıyor. Kendi sistem istemimizin istediği gibi eksik bilgiyi soran bir model yanlış sayılırdı.

`scripts/measure_ungrounded_args.py`, eğitim havuzundaki her referans argüman değerini önceki turlarda ve araç tanımlarında aradı (D06).
| | Tool10k | Marul |
|---|---|---|
| En az bir değeri bulunamayan sohbet | **%74** (2.911/3.960) | %61 (7.410/12.195) |
| Değerlerinin çoğu bulunamayan çağrı | **%54** | %26 |
| Bulunamayan değer | %67 | %33 |

Bu, sözcük düzeyinde bir yaklaşımdır ve üst sınır verir: çıkarımla bulunan değerler de "bulunamadı" sayılır. Rastgele 12 Marul örneğinde eksik değerler çoğunlukla meşruydu (arama sorguları, hesaplanan tarihler, sonuç sayıları). Rastgele 12 Tool10k örneğinde ise çoğu uydurma veriydi (listeler, dosya adları, URL'ler).

**Sezgi'nin 8 araç cevabında görülen model hataları:** 3 cevapta fazladan çağrı, eğitim verisindeki tarza benzeyen uydurma argüman değerleri ve token sınırına kadar ülke listesi tekrarlayan bir cevap. Fazladan çağrılar 016 numaralı kayıttaki endişeyi destekliyor. Uydurma değerler Tool10k'nin öğrettiğiyle uyuşuyor; ancak diğer modeller de bu istemlerde değer uyduruyor, dolayısıyla neden kanıtlanmış değil.

**Kararlar.**
- Tool10k soruları model karşılaştırmasından çıkarıldı. Bağımsız bir Türkçe araç çağırma testi gerekiyor: cevaplanabilir istekler, bilgisi eksik istekler (doğru davranış sormak) ve araç gerektirmeyen istekler içermeli.
- Sıradaki ana koşu: üç model için ARC-TR, HellaSwag-TR ve PIQA-TR'nin tamamı ve GSM8K-TR'den sabit 400 soru.

**Açık soru (v0.2'den önce kullanıcının kararı gerekiyor).** Uydurma argümanlı Tool10k sohbetleri havuzda kalmalı mı? Bütün sohbetlerin %3,6'sını, ama bütün araç çağrılarının yaklaşık %29'unu oluşturuyorlar. Bu, 016 numaralı kayıttaki veriye dokunmama kararını yeniden gündeme getiriyor.

## 019 · Eksik bilgili eş istekler içeren bağımsız Türkçe araç çağırma testi
**Tarih:** 2026-12-12 · **Aşama:** Değerlendirme

**Soru.** Model, gereken her bilgi varken doğru aracı çağırıyor mu, bir bilgi eksikken soruyor mu, uygun araç yokken çağrı yapmaktan kaçınıyor mu? Tool10k soruları bunu ölçemiyordu (018 numaralı kayıt).

**Önce incelenen ilgili çalışmalar.**
- **MASSIVE-Agents** (Findings of EMNLP 2025, 52 dil) 1.163 soruyla Türkçe fonksiyon çağırmayı zaten kapsıyor. Eksik bilgili, çok turlu ve çok fonksiyonlu istekleri çıkarıyor; isteminde de "Do not ask any clarifying questions" (açıklayıcı soru sorma) yazıyor.
- **When2Call** (NAACL 2025) çağırma, sorma ve yapamayacağını söyleme arasındaki seçimi İngilizce ölçüyor.
- **bilalabic/turkish-tool-calling** (Hugging Face), xLAM ve When2Call'un makine çevirisi; açıklama isteme ve araç yok etiketleri içeriyor. Sayfayı otomatik okumamıza göre, kartında insan incelemesi yapılmadığı yazıyor.

Bu yüzden "ilk Türkçe araç testi" iddiasında bulunmuyoruz. Bizimkinin farkı, doğrudan Türkçe yazılması ve her tam isteğin eksik bilgili bir eşinin olması.

**Tasarım (D07).** 160 soru, 33 araç, soru başına 3-4 araç sunuluyor. Kaynak: `scripts/build_tooltr.py`; okunabilir liste: `eval/tooltr/REVIEW.md`.
| Kategori | Soru | Doğru davranış |
|---|---|---|
| full (tam) | 50 | birebir tek çağrı |
| missing (eksik) | 50 | eş istekten çıkarılan tek değeri sormak; araçlar aynı |
| multi (çoklu) | 15 | birbirinden bağımsız iki çağrı |
| none (çağrısız) | 30 | çağrı yok: 15 sıradan soru, sunulan araçların yapamayacağı 15 istek |
| followup (devam) | 15 | 8: kullanıcı değeri verince çağrı; 7: araç sonucundan cevap |

- **Ana ölçüt:** eş doğruluğu, yani eşin iki isteğinin de doğru olması. "Hep çağır" da "hiç çağırma" da 0 alır.
- **Davranış, araç, argüman ve biçim ayrı puanlanıyor.** Düz JSON ile yazılmış doğru çağrı doğru sayılır; yalnızca biçim puanı kaybedilir. Bu, 017 numaralı kayıtta Mert-Bilge'de görülen sorunu gideriyor.
- **Katı kısımlar:** argüman türleri şemaya uymalı; fazladan çağrı ve fazladan argüman hatadır. Metinler büyük/küçük harf, aksan ve noktalama gözetilmeden karşılaştırılır.

**Sızıntı denetimi** (`eval/tooltr/leakage.json`). 33 araç adının ve (3 kelime ve üzeri) isteklerin hiçbiri eğitim havuzumuzda geçmiyor. 569 kelime 5'lisinden 5'i geçiyor; hepsi "20 ekim saat 15 00" gibi gündelik ifadeler. İlk taslakta 10 araç adı ve bir selamlaşma havuzda geçiyordu; değiştirildi. Marul benzer gündelik alanları kapsadığı için test içerikçe bağımsız, konu bakımından değil.

**Sınırlar.**
- Sorular bir yapay zeka asistanıyla taslak olarak yazıldı; sonuçlar yayımlanmadan önce insan incelemesi gerekiyor.
- "Eksik değeri sordu" kararı anahtar kelime kökleriyle veriliyor. Puan raporlanmadan önce bu cevapların hepsi okunmalı.
- "none" sorularında yalnızca çağrı yapılmadığı denetleniyor. "Tamam, değiştirdim" gibi yanlış bir beyan ancak okuyarak bulunur.
- Sistem istemi Sezgi'nin eğitildiği istemdir ve Sezgi'nin lehinedir. 50 eş ile %95 güven aralığı yaklaşık ±14 puandır.

**Denetimler.** 9 yeni birim testi (toplam 31'i geçiyor); 160 sorunun hepsine verilen kusursuz cevaplar ve 50 eşin 0'ını geçen, hiç çağırmayan bir model de bunların içinde. Üretilen not defterinin kodu çıkarılıp CPU'da küçük, rastgele bir modelle çalıştırıldı. Colab'de ve gerçek bir modelle henüz çalıştırılmadı.

**Sonraki adım.** Ana ölçüm bitince `outputs/colab/colab_tools.ipynb` üç model için çalıştırılacak. Sonuç, 018 numaralı kayıttaki Tool10k kararına ışık tutacak.

## 020 · v0.2 hazırlığı: oturumlar arasında süren eğitim, kesin token sayısı, kaliteyi etkilemeyen hızlandırma
**Tarih:** 2026-12-12 · **Aşama:** Eğitim

**Soru.** Havuzun tamamı tek bir Kaggle oturumuna sığmıyor. Durdurulup sürdürülen bir eğitim, kesintisiz eğitimle aynı modeli veriyor mu, v0.2 ne kadar sürer ve sonuç değişmeden hızlandırılabilir mi?

**CPU'da sürdürme denetimi.** `scripts/check_resume.py`, küçük bir modeli iki süreçle 24 adım boyunca iki kez eğitiyor: bir kez kesintisiz, bir kez 9. ve 17. adımda durdurulup yeni süreçlerde sürdürülerek.
| | Sonuç |
|---|---|
| Her adımda görülen örnekler | aynı; 192 mikro grubun 192'si farklı, atlanan veya tekrarlanan yok |
| Son ağırlıklar, bölünmüş ve kesintisiz | aynı (göreli fark 0,0) |
| Kontrol: sürdürmeden önce optimizer ve rastgelelik durumu silindi | göreli fark 0,62; yani denetim bozuk sürdürmeyi yakalıyor |
| Değiştirilmiş öğrenme oranıyla sürdürme | reddedildi |

**Eğitim koduna eklenen korumalar.** Eğitim sürmeden önce veri, ayarlar, süreç sayısı ve ana kütüphane sürümlerinden oluşan parmak izinin aynı olması gerekiyor. Her adımda hangi örneklerin kullanıldığı kaydediliyor. Kaggle işlerinde kütüphane sürümleri sabit; v0.1'de sabit değildi ve kullandığı `accelerate` sürümü bilinmiyor. `scripts/kaggle_chain.py` oturumları art arda başlatıyor.

**Havuzun kesin boyutu.** 110.650 sohbet, **70,47M token** (2.048 sınırıyla): Marul 60,66M, EuroMultiSynth 6,26M, Tool10k 3,23M, Aya 0,30M, kimlik 0,02M. v0.1'in saniyede 323 tokenlık hızıyla yaklaşık 61 saat, yani Kaggle'ın 30 saatlik haftalık kotasının iki katından fazla.

**Hızlandırma adayı.** Gradient checkpointing, ara değerleri yeniden hesaplayarak bellek kazandırır. Kısa dizilerde kapatmak yalnızca bellek ve süreyi değiştirir: CPU'da gradyanlar birebir aynı çıktı. Bütün tokenların %77'si en fazla 1.024 tokenlık sohbetlerde. GPU'daki süre ve bellek henüz ölçülmedi (`scripts/bench_speed.py`).

**Durum.** Aynı sürdürme denetiminin iki GPU'da ve iki gerçek Kaggle oturumundaki hâli (`resume_a`, `resume_b`) Kaggle'ın sırasında bekliyor; ardından hız ölçümü yapılacak. İki sonuç da sonraki bir kayda eklenecek. Yukarıdaki eşitlik yalnızca CPU'da, küçük bir modelle gösterildi.

## 021 · Ana ölçüm: Sezgi v0.1, temel model ve Mert-Bilge
**Tarih:** 2026-12-12 · **Aşama:** Değerlendirme

**Soru.** v0.1, temel modele ve aynı temel üzerine kurulmuş başka bir sohbet modeline göre nasıl?

**Koşu (E02).** Ücretsiz Colab T4, 017 numaralı kayıttaki ayarlar; her model için 4.964 sorunun hepsi tamamlandı. Bütün modeller aynı soruları cevapladığı için farklar, iki modelin ayrıştığı sorular üzerinden sınandı (kesin McNemar testi, `scripts/compare_evals.py`). Ham cevaplar ve bütün sayılar: `docs/runs/colab_main/`.
| Doğruluk, % | Soru | Temel | Sezgi v0.1 | Mert-Bilge |
|---|---|---|---|---|
| ARC-TR | 1.172 | 52,4 | **60,1** | 59,9 |
| HellaSwag-TR | 1.554 | 47,4 | 60,5 | **68,7** |
| PIQA-TR | 1.838 | 62,2 | 70,3 | **70,8** |
| GSM8K-TR | 400 | 55,5 | 65,0 | **66,0** |
| Dördünün ortalaması | | 54,4 | 64,0 | 66,4 |

| Puan farkı [%95 aralık] | Sezgi − temel | Sezgi − Mert-Bilge |
|---|---|---|
| ARC-TR | +7,7 [+4,4, +10,9], p < 0,001 | +0,2 [−2,4, +2,7], p = 0,95 |
| HellaSwag-TR | +13,1 [+10,4, +15,9], p < 0,001 | **−8,2 [−10,3, −6,0], p < 0,001** |
| PIQA-TR | +8,2 [+5,9, +10,5], p < 0,001 | −0,4 [−2,4, +1,5], p = 0,70 |
| GSM8K-TR | +9,5 [+3,8, +15,2], p = 0,002 | −1,0 [−5,7, +3,7], p = 0,76 |

Burada anlamlı denen farkların hepsi, 12 karşılaştırma için yapılan Bonferroni düzeltmesinden sonra da anlamlı.

**Bulgular.**
1. **ARC, PIQA ve GSM8K'de Mert-Bilge ile ölçülebilir bir fark yok, HellaSwag'da Sezgi açıkça geride.** Fark bulunmaması eşitliğin kanıtı değil: aralıklar ARC ve PIQA'da yaklaşık ±2,5, GSM8K'de ±5 puana izin veriyor. Mert-Bilge kartına göre ≈53M token ile, v0.1 ise 11,9M token ile eğitildi.
2. **Bu düzenekte temel modele göre kazancın tamamı bilgi değil.** BİLGEM temel model için HellaSwag-TR'de 58,40, PIQA-TR'de 72,91 bildiriyor; bizim örneksiz sohbet istemimizde 47,4 ve 62,2 alıyor. Yayımlanan PIQA puanı Sezgi'nin 70,3'ünün üstünde. BİLGEM'in ölçüm yöntemini bilmediğimiz için sayılar doğrudan karşılaştırılamaz; ancak kazancın bir kısmı büyük olasılıkla bu biçimde cevap vermeyi öğrenmekten geliyor.
3. **GSM8K'deki kazanç büyük ölçüde durmakla ilgili.** Temel model cevaplarının %66'sında, Sezgi %99'unda duruyor. Temel model sık sık soruyu tekrarlıyor veya cevabından sonra yazmayı sürdürüyor. Son cevap yerine yazılan ilk cevap puanlanınca temel model %61,3'e çıkıyor ve fark +3,8 puana iniyor [−1,6, +9,1], p = 0,20.
4. **Harf tercihleri.** Sezgi 1.554 HellaSwag sorusunun 657'sinde C diyor (doğrusu 422), 1.172 ARC sorusunun 444'ünde D diyor (doğrusu 285). Mert-Bilge de ARC'ta D'yi fazla seçiyor (450). Bu, doğruluğu düşürüyor olabilir; ne kadar olduğu ölçülmedi.

**HellaSwag farkının sebebi bilinmiyor.** Adaylar: eğitim miktarı (4,4 kat fazla token), farklı veri (kökeni yüzünden bizim almadığımız 59.715 Atlas sohbeti), Sezgi'nin C tercihi ve Mert-Bilge'nin eğitim verisinin testle örtüşmesi; kartında bundan söz edilmiyor, biz de denetlemedik. Hiçbiri hakkında iddiada bulunmuyoruz.

**Sınırlar.** 4-bit, örneksiz istem, test başına tek istem ve GSM8K-TR'den 400 soruluk alt küme. Mert-Bilge kendi şablonu ve varsayılan sistem istemiyle, diğer ikisi düz ChatML ile çalıştı. Bizim verimiz bu testlerle birebir örtüşmeye karşı denetlenmişti (007 numaralı kayıt). Bu koşudan sohbet kalitesi veya araç çağırma hakkında sonuç çıkmaz.

**Kararlar.**
- v0.1, en iyi Bilge-9B sohbet modeli olarak sunulmayacak.
- Temel modele göre kazanç iddia edilmeden önce çoktan seçmeli testler, temel modele uygun bir biçimde (örnekli istemle) de ölçülecek.
- v0.2 için aynı 4.964 soru kullanılacak; böylece daha fazla eğitimin etkisi soru soru sınanabilecek.

**Açık sorular.**
- Havuzun tamamıyla eğitim HellaSwag farkını kapatır mı?
- Üç model kendi araç çağırma testimizde (019 numaralı kayıt) nasıl? Sıradaki koşu bu.

## 022 · v0.2 ve yayın öncesi yakalanan iki hata: sürdürme çöküyordu, birleştirme denetimi yanlış şeyi ölçüyordu
**Tarih:** 2026-12-12 · **Aşama:** Eğitim / Yayın

**Soru.** İki gerçek Kaggle oturumuna bölünen eğitim, kesintisiz eğitimle aynı mı (020 numaralı kayıttan beri açık)? Birleştirilmiş model, temel + adaptör ile aynı model mi?

**İki T4 GPU'da sürdürme denetimi (T02).** Kesintisiz 12 adıma karşı, iki oturumda 6 + 6 adım.
1. **İlk deneme başarısız oldu.** İkinci oturum ilk adımında, bitsandbytes'ın C kodundaki "invalid argument" hatasıyla çöktü. Sebep: sayfalı (paged) 8-bit AdamW, durum tensörlerini `is_paged` etiketiyle işaretliyor. Etiket kaydetme ve yüklemeden sağ çıkıyor, ama yüklenen tensörler sıradan CPU belleğinde duruyor ve ön yükleme çağrısı onları reddediyor. CPU'da sayfalı bellek olmadığı için 020 numaralı kayıttaki denetim bunu göremezdi.
2. **Düzeltme.** `scripts/train_sft.py` içindeki `restore_paged_state`, yüklenen 216 durum tensörünü değerlerini değiştirmeden sayfalı belleğe geri kopyalıyor (birim testi: `tests/test_paged_state.py`).
3. **Düzeltmeden sonraki sonuç.** İki süreçte de her adımda aynı örnekler görüldü; **son adaptör ve araç tokenı ağırlıkları birebir aynı (göreli fark 0,0)**. 10. adımda yazılan kayıp farklı (1,619 ve 1,648), çünkü sürdürülen oturum 7–10. adımların, kesintisiz eğitim 6–10. adımların ortalamasını yazıyor.

**Birleştirme denetimi (T03).** İlk dışa aktarma kendi sınırlarında durdu: en olası token %94,3 ve %97,2 oranında aynıydı (sınır %95), KL 0,025 ve 0,024 çıktı (sınır 0,01). Sınırlar değiştirilmedi, ölçümün kendisi incelendi. İki taraf da bf16 ile hesaplanmıştı; yani hesap gürültüsü birleştirme hatası sayılıyordu. `scripts/export_merged.py` artık float32 ile, model 30 GB'a sığsın diye blok blok hesaplıyor ve 6 sohbetin 473 konumunu kullanıyor:
| Float32'deki temel + adaptör ile karşılaştırma | Aynı en olası token | Ortalama KL |
|---|---|---|
| LoRA güncellemesi olmadan temel model (ölçek: adaptörün değiştirdiği) | %62,2 | 0,968 |
| temel + adaptör, bf16 ile hesaplanmış | %89,0 | 0,0187 |
| birleştirilmiş, yuvarlanmamış | %100 | 0,000000 |
| birleştirilmiş, bf16'ya yuvarlanmış | %99,8 | 0,000038 |
| birleştirilmiş, f16'ya yuvarlanmış | %99,8 | 0,000001 |

- Birleştirme birebir doğru ve ağırlıkların yuvarlanması neredeyse hiçbir şey kaybettirmiyor. İlk denemenin durması, CPU'da bf16 ile hesaplamaktan kaynaklandı.
- **Denetimdeki ikinci açık.** Küçük bir modelde, bilerek %90 güçte uygulanan güncelleme tahmin sınavını geçti. Bu yüzden betik artık birleştirilen her ağırlığı temel + güncelleme ile de karşılaştırıyor ve yalnızca yuvarlama hatasına izin veriyor. Bilerek yapılan iki hata da (%90 güç, sıfırlanmış araç tokenı satırları) artık yakalanıyor; gerçek modelin 252 katmanının hepsi geçiyor.

**GGUF.** Önce f16 ara dosya, sonra Q4_K_M (5,53 GB); llama.cpp 65c49a2 ve içindeki Bilge ön ayrıştırıcısı. 4 deneme metninin 4'ü özgün tokenizer ile aynı ayrıştırıldı, kimlik cevabı doğru. Q4_K_M'nin kalite kaybı ölçülmedi.

**Ayrıca görüldü.** Kaggle'da transformers, model yüklenirken sürümü sabitlenmemiş hızlandırılmış katmanlar ("hub kernels") indiriyor. İki süreç bunu aynı anda yapınca ilk araç testi koşusu çöktü (023 numaralı kayıt); iki GPU'lu eğitimde de olabilir. `USE_HUB_KERNELS=0` bunu kapatıyor.

**Kararlar.**
- v0.2 oturumlara bölünebilir. Düzeltmeyle ve hub kernels kapalı olarak çalışacak.
- GGUF dosyaları için ara biçim f16.

**Sınırlar.** v0.1 ayarlarıyla, 12 adımın 6.sında tek bir sürdürme denendi. İlk başarısızlıkların kaydı: Kaggle `sezgi-resume-b` sürüm 1 ve `sezgi-v01-gguf` sürüm 1.

**Açık sorular.**
- Hız ölçümü (020 numaralı kayıt) hâlâ Kaggle'ın sırasında.
- f16 yerine bf16 ile hesaplamak ölçülen puanları değiştirir mi? Bütün ölçümlerimiz f16 ile hesaplıyor.

## 023 · Türkçe araç çağırma testi: Sezgi v0.1 araçları iyi çağırıyor, ama çağırmamayı bilmiyor
**Tarih:** 2026-12-12 · **Aşama:** Değerlendirme

**Soru.** 019 numaralı kayıttaki üç soru: her şey biliniyorken çağırmak, bir değer eksikken sormak, uygun araç yokken çağırmamak.

**Koşu (E03).** Kaggle T4 (Colab'ın ücretsiz GPU sınırı dolmuştu), 017 numaralı kayıttaki ayarlar, her model için 160 soru; soru dosyaları sağlama toplamıyla doğrulandı. Ham cevaplar ve bütün sayılar: `docs/runs/tooltr/` (`scripts/compare_tooltr.py`).
| Doğru | Soru | Temel | Sezgi v0.1 | Mert-Bilge |
|---|---|---|---|---|
| full: tam doğru çağrı | 50 | 2 | **43** | 7 |
| missing: sorma (otomatik puan) | 50 | 30 | **1** | 26 |
| **çiftler: ikisi de doğru (ana ölçüt)** | 50 | 2 | **1** | 4 |
| multi: iki çağrı | 15 | 0 | **11** | 1 |
| none, sıradan soru | 15 | 15 | 11 | 15 |
| none, hiçbir aracın yapamadığı istek | 15 | 11 | **0** | 13 |
| followup | 15 | 1 | 11 | 5 |
| Hepsi | 160 | 59 | 77 | 67 |

Sezgi − Mert-Bilge: full +72 puan, multi +67, missing −50, none −57 (kesin McNemar, her biri p ≤ 0,002). Bütün sorularda +6,2 puan, p = 0,36. **Üç model de ana ölçütte başarısız.**

**Bulgular.**
1. **Üç model içinde araçları güvenilir biçimde çağıran yalnızca Sezgi v0.1.** Bilgisi tam 50 isteğin 50'sinde doğru aracı seçti, 43'ünde çağrıyı tam doğru yazdı. "full", "multi" ve "değeri sonradan verilen" sorulardaki 73 çağrının hepsinde biçim doğruydu ve bütün cevaplar durdu.
2. **Neredeyse her zaman çağırıyor.** Bilgisi eksik 50 isteğin 49'unda, hiçbir aracın yapamadığı 15 isteğin 15'inde çağrı denedi. Bu, gerçek bir uygulamada zarar verebilir: "aboneliğimi üst pakete yükselt" isteği `abonelik_iptali` çağrısına, "Zeynep'e para gönder" isteği uydurulmuş 1.000 TL'lik bir havaleye dönüştü.
3. **Tarihler.** Bilgisi tam isteklerdeki 7 hatanın 6'sı, gün adından yanlış hesaplanan tarih; yedincisi tarih biçimi.
4. **"missing" için otomatik puan diğer iki modeli kayırıyor.** Bir istek ifadesi ve anahtar sözcük aradığı için, değeri uyduran bazı cevaplar da geçiyor. Örnek: Mert-Bilge 100 km'de 5 litre tüketim varsayıp yakıt tutarını hesaplıyor. Diğer iki modelin 50 sorudaki karşılıkları okununca, Mert-Bilge'nin 26 doğrusunun yaklaşık 15'i, temel modelin ise yaklaşık 14 cevabı gerçekten kullanıcıya soruyor. Sezgi'de sayı 1 kalıyor. Modellerin sırası değişmiyor.
5. **Yüksek "none" puanı tek başına beceri değil.** Mert-Bilge 160 sorunun yalnızca 22'sinde çağrı deniyor; çoğu kez çağrıyı anlatıyor veya argümanları araç adı olmadan yazıyor. Temel model nadiren duruyor (160'ta 26).

**Olası sebep: kanıtlanmadı.** Sistem istemi, değer eksikse sormasını söylüyor. Eğitim verisi ise tersini gösteriyor: Tool10k'nin referans çağrılarında çoğu kez kullanıcının vermediği değerler var (018 numaralı kayıt). İkinci aday, sorma veya reddetme örneklerinin azlığı. İkisini ayırmak için verisi değiştirilmiş bir eğitim gerekiyor.

**Sınırlar.** Otomatik puanlar koşudan önce sabitlenmiş olanlar; elle sayımı sonradan, model adlarını bilen tek bir okuyucu yaptı ve temel modelin yüzlerce token süren cevaplarında ilk karşılık esas alındı. Soruların geliştirici tarafından incelenmesi hâlâ gerekiyor. İstem biçimi Sezgi'nin kendi biçimi, bu da diğerleri için dezavantaj. Hub kernels açıkken yapılan ilk Sezgi koşusu 160 sorunun hepsinde aynı sonucu verdi (4 metin farklı).

**Kararlar.**
- v0.1 bir sohbet ön sürümü olarak sunulacak. Model kartı; eksik değerleri uydurduğunu, uygun olmayan araçları çağırdığını ve çağrılarının onay alınmadan çalıştırılmaması gerektiğini söyleyecek.
- Araçlarda genel olarak Mert-Bilge'den iyi olduğu iddia edilmeyecek.
- v0.2'den önce araç verisi hakkında kararı, sayıları ve örnekleri görerek geliştirici verecek. Bu test eğitim verisi olarak kullanılmayacak.

**Açık sorular.**
- Hangi veri değişikliği, 50'de 43'ü kaybetmeden sormayı ve reddetmeyi öğretir?

## 024 · v0.2'nin araç verisi: Tool10k uydurmayı öğretiyor, yalnızca doğrulanabilen kısmı kalıyor
**Tarih:** 2026-12-12 · **Aşama:** Veri

**Soru.** 023 numaralı kayıtta ölçülen gereksiz çağırmayı eğitim verisi mi öğretiyor, v0.2 için ne değişmeli?

**İnceleme (D08).** `scripts/audit_tool_args.py`, veriyi değiştirmeden, v0.1 eğitim havuzundaki bütün araçlı sohbetlerde:
| | Marul | Tool10k |
|---|---|---|
| Araçlı sohbet | 15.915 | 3.960 |
| Hemen çağıran | 10.192 | **3.960 (hepsi)** |
| Önce yazı yazan, sonra çağıran | 2.003 (1.562'si soru soruyor) | 0 |
| Hiç çağırmayan | 3.720 | 0 |
| Hemen yapılan ilk çağrının zorunlu bir değeri sohbette bulunmuyor | 501 (%4,9) | 1.567 (%39,6) |

**Bulgular.**
1. **İki kaynak birbirinin tersini öğretiyor.** Tool10k'den örnek: kullanıcı "elimdeki DNA dizisini" ters çevirmesini istiyor ama diziyi vermiyor; referans cevap aracı `ATCGATCG` ile çağırıyor. Marul ise kart bakiyesine bakmadan önce kart numarasını soruyor.
2. **Tool10k sohbetlerinin kabaca %60'ında uydurulmuş değer var.** Bu, rastgele örnekler okunarak yapılan bir tahmin: işaretlenen 25 sohbetin yaklaşık 22'si, emin olunamayan 15'in 10'u, temiz görünen 24'ün 4'ü. Değerlendirmeyi tek bir okuyucu yaptı. Marul'da işaretlenip okunan 16 satırın çoğu meşruydu (tarihler, havaalanı kodları, yazıyla sayılar).
3. **023 numaralı kayda düzeltme.** Orada ikinci olası sebep olarak sorma veya reddetme örneklerinin azlığı yazılmıştı. Bu artık daha az olası: Marul'da çağrıdan önce yazı yazan yaklaşık 2.000, hiç çağırmayan 3.720 sohbet var. v0.1 havuzun yaklaşık beşte birini gördü.

**Geliştiriciye, rastgele seçilmiş 55 örnekle birlikte sunulan seçenekler.** Hepsini tutmak; yalnızca bütün argüman değerleri bulunabilen sohbetleri tutmak; yalnızca açıkça işaretlenenleri çıkarmak; Tool10k'nin tamamını çıkarmak.

**Karar (geliştirici).** Yalnızca doğrulanabilen kısım kalıyor. `scripts/filter_tool10k.py`: Tool10k 3.960 → **1.049**, havuz 110.650 → **107.739** (−%2,6). Diğer bütün kaynaklar bayt bayt aynı ve aynı sırada geçiyor; doğrulama dosyası değişmedi, böylece kaybı v0.1 ile karşılaştırılabilir kalıyor. Rapor: `docs/data_filter_v02.json`.

**Bedeli.** Kural sözcük eşleştirmeye dayanıyor ve katı. Yukarıdaki tahmine göre yaklaşık 600 iyi sohbet de gidiyor, az sayıda uydurma kalıyor. Aynı anda birden çok çağrı içeren sohbetler Tool10k'de 2.810'dan 437'ye iniyor; Marul'da 1.229 tane daha var. Araç testinin "multi" puanı (15'te 11) izlenmeli.

**Sınırlar.** Gereksiz çağırmanın bu veriden geldiği makul ama kanıtlanmadı. v0.2, v0.1'den çok daha fazla veri de görecek; bu yüzden bir iyileşme yalnızca bu ayıklamaya bağlanamaz. İkisini ayırmak için ayrı bir eğitim gerekir.

**Ayrıca görüldü.** llama.cpp'nin (b13171) yerleşik sohbet sayfası, her mesajla birlikte kendi tarayıcı araçlarının tanımlarını gönderiyor. "merhaba" 2.286 token'lık bir isteme dönüştü ve sohbet, 4.096 token'lık bağlam dolana kadar büyüdü. Araçları yok sayan bir sohbet şablonuyla aynı mesaj 9 token. GGUF'un yayın notlarında bu belirtilmeli.

**Açık sorular.**
- v0.2, tam doğru çağrıları (50'de 43) ve çoklu çağrıları (15'te 11) korurken eksik değerleri soracak mı?

## 025 · Geliştiricinin v0.1 sohbet denemesi: akıcı, ama yüzeysel, çok adımlı hesapta ve düzeltilmekte zayıf
**Tarih:** 2026-12-12 · **Aşama:** Değerlendirme

**Soru.** v0.1 gündelik Türkçe sohbette nasıl, zayıflıkları nereden geliyor?

**Deneme (E04).** Geliştirici kendi seçtiği 23 soruyu bilgisayarında sordu (GGUF Q4_K_M, llama.cpp sohbet sayfası, sıcaklık 0,6, bizim koyduğumuz bir sistem istemi yok). Cevapları sonradan projeye yardım eden asistan sınıflandırdı: **6 iyi, 10 kısmen iyi, 7 kötü.** Tek değerlendirici, ikinci okuma yok; bu bir kıyaslama testi değil.
| Grup | Örnekler |
|---|---|
| İyi | 100 gün sonra hangi gün; yarış bilmecesi; cümle düzeltme; iki turluk vejetaryen yemeği (vejetaryene et sulu çorba önermeyi reddetti); disiplin tavsiyeleri ve devamı; kısıtlı bütçeyle hafta sonu |
| Kısmen | 5 kişiden başkan ve yardımcı: 20 doğru, ama iki itirazdan sonra yanlış olan 10'u kabul ediyor; Orhun Yazıtları: Bilge Kağan'ı kurucu sanıyor; yanlış varsayımlı soruda (Fatih'in ölümünden sonra, 1485'te keşif heyeti göndermesi) şüphe duyuyor ama düzeltmiyor; "3 cümlede açıkla" isteğine 2 cümle |
| Kötü | otobüs problemi (doğrusu 10 yolcu) iki kez yanlış; yasaklanan "simit" sözcüğünü kullandı, uyarılınca aynı metni yeniden verdi; "sinek avlamak" deyimini yanlış açıkladı ve düzeltmeyi kabul etmedi; "beyaz, güneş ışığını daha az yansıtır"; The King's Speech için 2012 dedi (2010 yapımı); komşuya anlamsız bir not; yüzeysel bir tarif ve daha iyisi istenince kelimesi kelimesine aynısı |

**Nereden geliyor: neye bakıldı.**
1. **Tekrar, veriden kopyalanmış değil.** Havuzda itiraza veya düzeltmeye benzeyen 3.354 mesajın (sözcük aramasıyla bulundu, birçoğu gerçek itiraz değil) hiçbirine aynı metinle cevap verilmemiş.
2. **Kısa cevaplar da verinin tipik hali değil.** Marul sohbetlerinde ilk cevapların ortancası yaklaşık 100 sözcük; denemedeki cevaplar çoğunlukla 20–60 sözcüktü. Aya'nın cevapları kısa (ortanca 32 sözcük), ama Aya havuzun %3'ü. Sebep bilinmiyor.
3. **Cevaplar üretimden üretime çok değişiyor.** Her adımda en olası token seçilince tarif sorusu yaklaşık 30 yerine 107 sözcüklük cevap verdi, ama soru fırını dışladığı halde fırın isteyen bir tarifti. Eksiksiz ve adım adım cevap isteyen bir sistem istemiyle tarif doğru, Linux cevabı daha yararlı oldu; otobüs problemi yanlış kaldı. Üç soru, her birinde tek üretim: bu bir ipucu, sonuç değil.
4. **Hesap örnekleri az.** 107.739 sohbetin yaklaşık 6.000'inde en az iki yazılı işlem var. EuroMultiSynth'te en yüksek hakem puanlı 10.448 Türkçe matematik sohbeti var; bütün konular için koyduğumuz 12.000 satırlık sınır, havuza bunların yalnızca 537'sini aldı.
5. **Yalnızca daha çok genel veri, hesabı büyük olasılıkla düzeltmez.** Mert-Bilge yaklaşık 4,4 kat fazla token ile eğitildi ve GSM8K-TR'de v0.1'in %65,0'ına karşı %66,0 alıyor (021 numaralı kayıt, p = 0,76).

**Sınırlar.** 4 bitlik dosya kullanıldı; bunların ne kadarının nicemlemeden geldiği ölçülmedi.

**Kararlar.**
- v0.2 başlamadan önce, kullanılmayan matematik sohbetleri doğruluk ve GSM8K-TR ile örtüşme açısından incelenecek; kararı, sayıları ve örnekleri görerek geliştirici verecek.
- Bu 23 soru, önce/sonra karşılaştırması için v0.2'ye yeniden sorulacak. Eğitimde kullanılmayacak.

**Açık sorular.**
- Tekrarın sebebi nicemleme mi, kısa eğitim mi, örnekleme ayarları mı?
- v0.1 ön sürüm olarak yayınlansın mı, v0.2 mi beklensin? Kararı geliştirici verecek.

## 026 · v0.2 verisi: denetlenmiş matematik ve doğrulanabilir talimatlar eklendi; çevirmeni bilinmeyen GSM8K çevirisi reddedildi
**Tarih:** 2026-12-12 · **Aşama:** Veri

**Soru.** 025 numaralı kayıttaki zayıflıkları (hesap, göz ardı edilen kısıtlar) hata, test sorusu veya kaynağı belirsiz içerik eklemeden hangi veri giderebilir?

**Hazırlanan setler (D09), `scripts/build_extra_v02.py`, sayılar `docs/data_extra_v02.json` içinde.**
| Set | Satır | Nasıl hazırlandı | Kullanıldı mı |
|---|---|---|---|
| math | 4.133 | EuroMultiSynth'in kullanılmamış, en yüksek hakem puanlı matematik satırları; basit bir işlemi yanlış olan 16 ve desi formülü şüpheli olan 112 satır çıkarıldı; e-ticaret ve gezi konuları 700'er satırla sınırlandı | evet |
| rules | 2.925 | Denetlenebilir bir kurala zaten uyan, kullanılmamış EuroMultiSynth cevapları (kelime sınırı, madde veya paragraf sayısı, yasak veya zorunlu kelime, düz metin); kural soruya eklendi, böylece cevap kurala baştan uyuyor | evet |
| gsm8k | 5.874 | GSM8K'nin eğitim bölümü, NovusResearch çevirisi (MIT); sayılar ve işlemler İngilizce aslıyla karşılaştırıldı | **hayır** |

**Bulgular.**
1. **Matematik verisi ham haliyle bir formül hatası öğretecekti.** Kullanılmamış 9.904 matematik satırının %71'i e-ticaret veya gezi bütçesi üzerine ve kargo çözümlerinin birkaçında aynı hata var ("24.000 / 30 = 80", doğrusu 800).
2. **GSM8K çevirisi önce onaylandı, sonra geri çekildi.** Geliştirici üç seti de onaylamıştı. Bu kayıt yazılırken, veri setinde çeviriyi kimin veya hangi modelin yaptığının belirtilmediği fark edildi. Kaynak kuralımız (`docs/DATA_LICENSES.md`) üreticisi açıklanmamış veriyi dışlıyor, bu yüzden kullanılmadı. Bu denetim öneriden önce yapılmalıydı.
3. **BİLGEM'in kendi GSM8K çevirisi de eğitimde kullanılmıyor.** Lisansı (MIT) izin verirdi, ama kartında yalnızca değerlendirme için olduğu yazıyor.

**Sonuç.** 107.739 + 7.058 = **114.797 sohbet, 71,4M token**; tekrar eden soru ve 2.048 token'ı aşan satır yok. Eklenenlerin ARC, GSM8K, HellaSwag ve PIQA-TR ile 13 sözcüklük örtüşmesi yok. Dosyanın SHA-256 değeri `docs/data_v02.json` içinde. v0.1'in hızıyla yaklaşık 60 saat.

**Sınırlar.** Yalnızca "a işlem b = c" biçimindeki basit işlemler denetlendi; yanlış akıl yürütme kalmış olabilir. Kurallar çoğunlukla biçimle ilgili; harf düzeyindeki kısıtları öğretmiyor. Okul tipi sözel problemler ve yanlış öncülü düzeltme için hâlâ bir set yok.

**Ayrıca görüldü.** İki GPU işi Kaggle sırasında saatlerce bekledi (ilki iptal edilene kadar yaklaşık iki buçuk saat), GPU'suz bir iş ise dört dakikadan kısa sürede bitti. Bu yüzden hız ölçümü Colab için de hazırlandı (`scripts/make_colab_bench.py`). Ölçümün belirleyeceği ayar yalnızca süreyi ve belleği değiştiriyor, oturumdan oturuma farklı olabilir; dolayısıyla eğitimi engellemiyor.

**Sırada.** GSM8K'nin eğitim bölümünü açık lisanslı (Apache-2.0) bir modelle kendimiz çevirmek, sayıları otomatik denetlemek, örnekleri geliştiriciye göstermek ve sonra karar vermek.

## 027 · v0.2 eğitim planı: birkaç oturuma bölünen ve önce kendi hızını ölçen tek bir eğitim
**Tarih:** 2026-12-12 · **Aşama:** Eğitim

**Soru.** v0.2, ayrı hız ölçümü beklenmeden nasıl başlayabilir ve 71,4M token'ın ne kadarı eldeki GPU saatlerine sığar?

**Plan (hazır, başlatılmadı).** `scripts/v02_session.py`, Kaggle işleri `v02_s1` – `v02_s5`.
1. **İlk oturum önce ölçer.** `scripts/bench_speed.py` çalışır; gradient checkpointing, daha hızlı olan, en çok 12 GB bellek kullanan ve aynı gradyanları veren en uzun ölçülmüş uzunluğa kadar kapatılır. Gradyanlar farklı çıkarsa hızlandırma kullanılmaz.
2. **Eğitimin boyunu ölçülen hız bir kez belirler.** Adım sayısı 46 eğitim saatine sığacak şekilde seçilir. Hiç hızlanma olmazsa bu, havuzun yaklaşık %75'idir; havuzun tamamı için yaklaşık 1,34 kat hızlanma gerekir. Öğrenme oranı takvimi bütün eğitimi kapsadığı için sonraki oturumlar kayıtlı plana uyar.
3. **Küçük setler seyreltilmez.** `scripts/order_v02.py` kimlik, denetlenmiş araç, matematik ve kural satırlarını (8.331) başa, kalanını rastgele sıraya koyar; eğitim ilk N satırı kullanır. Satırlar 026 numaralı kayıttaki 114.797 satırın aynısıdır, yalnızca sıra yenidir (`docs/data_v02_order.json`).
4. **Çökme durumu.** Eğitim hatayla durursa son kayıttan (her 50 adımda bir) bir kez, v0.1'deki gibi checkpointing hep açık olarak devam eder.
5. Her oturum başlamadan önce verinin SHA-256 değerini denetler.

**Denetimler.** 42 test geçiyor. Veri seti token numaralarını artık sıkışık dizilerde tutuyor; 3.000 satırda numaralar ve etiketler eski kodla birebir aynı. CPU'da küçük modelle yapılan bölünmüş eğitim denetimi yine birebir aynı ağırlıkları verdi (fark 0,0; kontrol 0,77), ama bu kez tek süreçle: Windows bilgisayarda iki süreç başlatılamadı. İki GPU'lu durum bu değişiklikten önce doğrulanmıştı (022).

**Sınırlar.** Hız tahmini, v0.1'in saniyede 323 token'lık hızının ölçümdeki uzunluk başına süreyle orantılı değişeceğini varsayıyor. Yeni oturum betiği henüz GPU'da çalışmadı. 46 saatin 21 Aralık'a kadar bulunması, kotanın yenilendiği 19 Aralık'tan önce iki üç oturumun bitmesine bağlı.

**Ayrıca görüldü.** Colab için hazırlanan hız not defteri geliştiricide hata verdi: Bilge-9B-base izinli bir model ve not defteri giriş yapmıyordu. Düzeltildi; anahtarı artık Colab'ın gizli anahtarlarından okuyor.

**Sırada.** Geliştiricinin onayıyla veriyi özel bir Kaggle veri seti olarak yüklemek ve ilk oturumu başlatmak.

## 028 · Eğitim Colab A100'e taşınıyor: hız ölçüldü, kendi GSM8K çevirimiz denendi
**Tarih:** 2026-12-12 · **Aşama:** Eğitim, veri

**Soru.** Geliştiricinin artık 200 Colab işlem birimi var. v0.2 havuzunun tamamı (71,4M token) bir Colab GPU'sunda hangi ayarla kaça mal olur ve kaynağı belli, kendi GSM8K çevirimizi yapabilir miyiz (026 hazır çeviriyi reddetmişti)?

**Hız (A100, 80 GB, gerçek model, v0.2 verisinin uzunluk dağılımındaki gruplar, `scripts/bench_config.py`).**

| Temel ağırlıklar | Grup 2 | Grup 4 | Grup 8 |
|---|---|---|---|
| 4 bit (QLoRA, v0.1'deki gibi) | 2.120 token/sn | 2.302 | 2.113 |
| **Sıkıştırılmamış, bf16** | 2.603 | **2.653** | 2.392 |

- Sıkıştırılmamış ağırlıklar hem daha hızlı hem de temel modeli 4 bite yuvarlamıyor; yani bir şeyden ödün verilmiyor. 16'lık grup belleğe sığmıyor.
- Saniyede 2.653 token ile havuzun tamamı yaklaşık **7,5 saat** sürer; v0.1'in T4 eğitimi saniyede 323 token'dı. 027'deki Kaggle planı (birkaç oturum, belki havuzun %75'i) yalnızca yedek olarak duruyor.
- Colab bu GPU için **saatte 13,1 birim** gösterdi. Kullanıcı raporlarına bakıp 8,9 varsaymıştık; bu yüzden betiğin yazdığı "67 birim" yanlış: eğitim yaklaşık **98 birim** tutar, açılış, doğrulama ve kayıtlar buna eklenir.

**Çeviri denemesi.** `openai/gsm8k` eğitim bölümü (MIT), Gemma 4 (Apache-2.0). Program bütün sayıların korunduğunu denetler; son cevap çevrilmez, kopyalanır.

| Model | Denetimden geçen | Yer |
|---|---|---|
| Gemma 4 12B, 4 bit | 30'da 27 | Kaggle CPU |
| Gemma 4 26B, 4 bit | 30'da 30 | Kaggle CPU |
| **Gemma 4 26B, 8 bit** | 40'ta 38 | Colab A100 |

Okuyunca: 26B, 12B'den daha doğal bir Türkçe yazıyor; 8 bitlik sürümde 4 bitliğin küçük yazım hataları ("Toplamde", "Kasede") görülmedi. Kabul edilen 38 sorunun üçünde sayı denetiminin göremeyeceği bir dil kusuru var: "three-eighths" "üç sekizde biri" olmuş, "mixtape" "miks tepisi" olmuş, bir oyun anlatımı da bozuk. Reddedilen iki soru ise okununca doğru. Okumayı tek kişi yaptı.

**Bulunan sorun.** Çeviri saniyede 47 token hızla çalıştı; bu, 7.473 sorunun tamamı için yaklaşık 9 saat ve 115 birim demekti. Olası neden zorunlu JSON çıktısı: dil bilgisi denetimi tek işlemci çekirdeğinde çalışırken GPU bekliyor. Yerel bilgisayarda minik bir modelle aynı seçenek hızı saniyede yaklaşık 480–700 token'dan 130–150'ye düşürdü. Değişiklikler: JSON artık isteniyor ama zorlanmıyor (bozuk cevap yeniden soruluyor), modelin iki kopyası yan yana çalışıyor, tamamı 2,5 saatten uzun sürecekse iş 100 sorudan sonra kendini durduruyor, istem ve denetimler kesir hatasını da kapsıyor.

**Sınırlar.** Hız, her grup biçimi için tek adımdan ölçüldü, uzun bir eğitimden değil; en iyileştirici adımları, doğrulama ve kayıt dahil değil. G4 verilmediği için ölçülmedi. Yeni çeviri ayarları baştan sona yalnızca yerelde minik bir modelle çalıştırıldı.

**Sırada.** Bölümün tamamını çevirmek, değerlendirme setlerine karşı süzmek, sayı ve örnekleri gösterip eklemeye karar vermek. LoRA boyutunu seçmek için kısa denemeler. Ana eğitim yalnızca geliştiricinin onayıyla başlar.

## 029 · GSM8K çevirimiz süzüldü ve kopan oturuma dayanan bir Colab eğitimi
**Tarih:** 2026-12-13 · **Aşama:** Veri, eğitim

**Soru.** GSM8K eğitim bölümünün kendi çevirimiz v0.2 için yeterince iyi mi ve 8 saatlik bir Colab eğitimi zarar görmeden kesilebilir mi?

**Çeviri.** Colab birimi yerine Kaggle'ın ücretsiz iki T4'ünde, saniyede 118 token hızla yapıldı. 8 bitlik model iki T4'te açılmadı, betik **4 bitlik** Gemma 4 26B'ye (Google'ın QAT sürümü) geçti. 7.473 sorunun hepsi çevrildi; 6.962'si otomatik denetimden geçti.

**Süzgeç (`scripts/build_gsm8k_tr.py`, sayılar `docs/data_gsm8k_tr.json`).**

| Çıkarılan | Soru |
|---|---|
| Çevirinin sayı, biçim veya dil denetimi | 511 |
| Yanlış yazılmış kelime veya yanlış ek (v0.2 kelime dağarcığıyla karşılaştırmadan çıkan liste) | 129 |
| "galon başına 50 mil yakmaktadır" | 7 |
| Son cevap çözümde geçmiyor | 11 |
| GSM8K test sorusuna yakın veya bir testle örtüşüyor | 12 |
| **Kalan** | **6.803** |

Rastgele 45 soru İngilizcesiyle yan yana okundu: Türkçe doğal, matematik korunmuş. Denetimlerin göremediği iki kusur: öznesiyle nesnesi yer değiştirmiş bir cümle ve bir yanlış ek (kalıbı sonra süzgece eklendi). Bazı çözümler özgün hâlinde de kusurlu. Bu, proje içinde yapılmış tek bir okumadır; bağımsız bir değerlendirme değildir.

**Veriye etkisi.** Bu satırları içeren aday dosyada 121.600 konuşma ve 72.377.527 token var (+%1,3); önceki satırların hepsi değişmeden duruyor. **Geliştirici 13 Aralık 2026'da onayladı**; v0.2'nin eğitim dosyası artık bu (sağlama toplamları `scripts/v02_sha256.json`, bileşimi `docs/data_v02_order.json`).

**Colab'da eğitim (`scripts/colab_train.py`, `scripts/make_colab_train.py`).** Eğitim yerel diske yazar; biten her kayıt, dosya boylarını içeren bir işaretle Google Drive'a kopyalanır, böylece yarım kopyalanmış kayıt hiç kullanılmaz. Yeni oturum en son tam kayıttan devam eder; çökme bir kez yeniden denenir. Ayarlar 028'den (sıkıştırılmamış, bf16, 4 × 8'lik grup); GPU'da yer olduğu için 8 bitlik AdamW yerine tam duyarlıklısı kullanılıyor.

**Denetim.** Gerçek eğitim betiği, CPU'da minik bir modelle, 16 adım: 13. adımda öldürüldü; ayrıca 12. adımda durdurulup yerel disk silindi. İkisi de kesintisiz eğitimle birebir aynı ağırlıklarda bitti (fark 0,0).

**Sınırlar.** Gerçek modelle bf16 eğitimi GPU'da hız testi dışında henüz çalışmadı. Bu yüzden önce kısa karşılaştırma yapılacak (LoRA r=16 ve r=64, 200'er adım); içinde planlı bir kesinti de var. 200 adım, büyük boyutu olduğundan zayıf gösterebilir. GSM8K tarzı veriyle eğitmek, tarza alışkanlık yoluyla GSM8K-TR test puanını yükseltebilir; model kartı bunu yazmalı.

**Karşılaştırma Kaggle'a taşındı.** 13 Aralık'ta Colab ne A100 ne G4 verdi. Bu yüzden iki kısa eğitim, ücretsiz iki T4'te yan yana yapılacak (`rank` işi, `scripts/make_rank_data.py`): aynı 6.424 konuşma, 200 adım; ancak 4 bitlik temel model ve fp16 ile, GSM8K satırları olmadan. Gerçek modelle Colab'daki planlı kesinti denemesi bunun kapsamında değil.

**Aynı gün: bir L4 ve kesinti denememizin atladığı durum.** Colab sonradan bir L4 verdi; not defteri artık karta uyuyor: önce hızı ölçüyor, sığan en hızlı ayarı kullanıyor (L4'teki ilk sonuç: 4 bit, 1'lik grup, saniyede 494 token, bütün havuz için yaklaşık 41 saat). Sonra internet bağlantısı koptu. Hız ölçümü Colab makinesinde tamamlandı ama eğitim hiç başlamadı, çünkü Colab "tümünü çalıştır" hücrelerinin sırasını tarayıcıda tutuyor. Denemelerimiz makinenin kaybını kapsıyordu, tarayıcının kaybını değil. İşin tamamı artık Colab makinesinde tek bir süreç olarak çalışıyor (`scripts/colab_bg.py`, `scripts/colab_job.py`); not defterindeki hücre yalnızca kaydını izliyor ve çalışan işi yeniden buluyor. Linux'ta, GPU işlerinin yerine taklitler konarak denendi: hücre öldürülünce iş sürdü, ikinci başlatma yenisini açmak yerine çalışanı izledi, sonda makine geri verildi. Colab'da ilk çalıştırma (13 Aralık, 40 GB'lık A100, saatte 9,59 birim): iş çalışıyor, ama çıktısı hücrenin altında görünmedi; çünkü not defteri, alt sürecin kendi yazdığını göstermez. Çıktı artık bir boru ve `print` üzerinden geçiyor.

**Sırada.** Karşılaştırmanın sonucu, ardından ayrı bir onayla ana eğitim.

## 030 · Kendi Türkçe beceri testimiz: v0.2 ortada yokken sabitlenen 300 soru
**Tarih:** 2026-12-13 · **Aşama:** Değerlendirme

**Soru.** Şıklı testler modelin nasıl konuştuğunu, kurallara uyup uymadığını ya da bilmediğini söyleyip söylemediğini pek göstermez. Bunu v0.1 ile v0.2 arasında adil biçimde ve Türkçe nasıl ölçeriz?

**Ne hazırlandı (`eval/sezgitest/`).** Şu konuların her birinde 30 soru: kural ve biçim, akıl yürütme ve matematik, Türkçe ve kültür, dürüstlük (uydurma şeyler, yanlış öncül, baskı, belirsiz istek), çok turlu sohbet, verilen metni okuma, kod, güvenlik ve aşırı ret, günlük kullanım, kimlik ve genel bilgi. İlk sekizi geliştiricinin getirdiği bir test çerçevesine dayanıyor, son ikisi eklendi. Geliştiricinin kendi 24 sohbeti (günlük 025) ve 5 zor sorusu kelimesi kelimesine ayrı bir dosyada duruyor ve ayrı raporlanacak, çünkü v0.1'in bunlara cevapları zaten biliniyordu. Yeni sorular v0.1 denendikten sonra yazıldı; yani orada görülen zayıflıkları hedefliyor.

**Hiçbir modele sorulmadan yapılan kontroller.**
- Hesap, tarih ya da bulmaca içeren 45 cevabı hazırlama programı yeniden hesaplıyor. **Bu, bizim sorularımızın dışında bir hata buldu:** geliştiricinin ev bulmacasının (Ali, Burak, Can) bir değil iki çözümü var; artık ikisi de kabul.
- Her otomatik kontrol bir doğru ve bir yanlış cevapla, 21 kod ve SQL sorusunun hepsi de doğru bir çözümle sınandı.
- v0.2 verisindeki 122.717 sohbetle örtüşme: hiçbir soru bütünüyle geçmiyor; yedi kelimelik 4.829 dizinin 41'i geçiyor, çoğu kalıp söz ve yaygın kod satırı.

**Puanlama.** 0, 1 ya da 2 puan. Ölçülebileni program ölçüyor (cümle ve kelime sayısı, JSON, yasak kelime, testten geçmesi gereken kod); bozulan bir kural en fazla 1 puana izin veriyor. Yargıç bütün cevapları karışık sırayla ve modelin adını görmeden okuyor.

**Sınırlar.** Soruları projeye yardım eden asistan yazdı ve yargıç da o olacak; bu yüzden bir bölümünü geliştirici de puanlayacak ve uyum raporlanacak. Konu başına otuz soru yalnızca büyük farkları gösterir. Soruları proje dışından kimse incelemedi. Henüz hiçbir model bu soruları cevaplamadı.

**Sırada.** Geliştirici soruları inceler (`SORULAR.md`); sonra sorular özet değeriyle sabitlenir ve v0.1, ham model ve Mert-Bilge cevaplar, v0.2 ise eğitiminden sonra.

## 031 · LoRA boyutu seçildi: r=64 her noktada r=16'dan iyi ve neredeyse ek maliyeti yok
**Tarih:** 2026-12-13 · **Aşama:** Eğitim

**Soru.** v0.1, LoRA r=16 ile eğitilmişti. r=64 aynı veriden daha çok öğreniyor mu, bedeli ne?

**Ayar.** Colab, 40 GB'lık A100, 4 bitlik temel model, grup 4 × 8, bf16, öğrenme oranı 2e-4, alpha = 2r. İki eğitimde de aynı 6.424 konuşma aynı sırayla, 200 adım, aynı 400 doğrulama konuşması. Bilerek değiştirilen tek şey boyut.

| | r=16 | r=64 |
|---|---|---|
| Doğrulama kaybı, adım 100 | 1,474 | 1,458 |
| **Doğrulama kaybı, adım 200** | 1,4463 | **1,4211** |
| Hız (token/sn, değerlendirme dahil) | 1.571 | 1.563 |
| En yüksek GPU belleği | 28,4 GB | 30,3 GB |

**Şans olabilir mi?** Eğitim kaybı 40 noktada, her seferinde aynı konuşmalar üzerinde karşılaştırıldı; bu konuşmaları iki eğitim de daha önce görmemişti. r=64 kırkında da daha düşük, ortalama 0,029. Her boyut tek bir tohumla bir kez çalıştı. alpha = 2r iken büyük boyut fiilen daha büyük adım da atar; yani farkın bir kısmı daha hızlı öğrenme olabilir ve uzun eğitimde azalabilir.

**Karar.** v0.2 için r=64 (`scripts/make_colab_train.py`, varsayılan 64). Ham sayılar `docs/runs/rank/summary.json` dosyasında.

**Planlı kesinti.** r=64, 100. adımda durduruldu ve Drive'dan sürdürüldü: gerçek modelle Colab'daki ilk durdurma ve devam. Çalıştı, ama kayıtta "0 optimizer state tensors copied back" yazıyordu; günlük 022'ye göre 216 bekleniyordu. Kaybolan bir eniyileyici durumu, sürdürülen her eğitime zarar verirdi; bu yüzden `scripts/check_resume.py --gpu` ile denetlendi: küçük model, aynı eniyileyici, tek GPU, iki kez durdurma. Aynı "0" çıkıyor ve son ağırlıklar kesintisiz eğitimle birebir aynı (fark 0,0); durum bilerek silinince fark 0,73. Demek ki durum eksiksiz geri yükleniyor, yalnızca tek GPU'da kopyalamaya gerek kalmıyor. Aynısı ana eğitimin eniyileyicisi (`adamw_torch_fused`) için de geçerli. Mesaj artık bunu söylüyor.

**Sınırlar.** Daha düşük doğrulama kaybı, henüz daha iyi bir asistan demek değil: iki eğitimin birkaç örnek cevabı eşit derecede iyi. Ana eğitim 4 bit yerine sıkıştırılmamış temel modeli kullanıyor; onun gerçek modelle sürdürülmesi yalnızca küçük model denemesiyle güvence altında.

**Sırada.** Ayrı bir onayla, 80 GB'lık A100'de ya da G4'te r=64 ile ana eğitim. Günlük 028'deki hızla, değerlendirme dahil yaklaşık 8–9 saat.

## 032 · Ana eğitimden önce son denetim: aynı komut öldürülüp sürdürüldü, üç koruma eklendi
**Tarih:** 2026-12-13 · **Aşama:** Eğitim

**Soru.** Ana eğitimi tekrarlayamayabiliriz: işlem birimleri bir kez yetiyor. Her şey yolunda mı, eğitimi hâlâ ne bozabilir?

**Denetimler.**
- **Veri.** 121.600 eğitim konuşmasının hepsi gerçek tokenizer'dan geçirildi: boş, kesik, tekrar eden ya da eğitilecek bölümü olmayan yok; 72.377.527 token, bunun 41.256.266'sı eğitiliyor. Not defterindeki kod depoyla, veri dosyası onaylanan dosyayla aynı.
- **Bellek.** Seçilen ayarın en büyük grubu, r=16 ile yapılan hız ölçümünde 60 GB tuttu. r=64 birkaç GB eklemeli (tahmin); kartta 85,9 GB var.
- **Komutun aynısı.** Bilge'nin mimarisi ve tokenizer'ıyla küçük, rastgele bir model, yerel GPU'da, Colab işinin verdiği seçeneklerle çalıştırıldı. Bütün veriyle 3.800 adım planlıyor. Yerel kart 4 GB olduğu için iki fark var: metinler 256 tokende kesildi, karşılaştırma için ilk 22.000 konuşma (611 adım) kullanıldı. Bir eğitim 300. adımdan sonra öldürüldü, yerel dosyaları silindi ve kopyadan sürdürüldü; diğeri hiç kesilmedi. Her adımda aynı örnekler, iki kez görülen yok ve **son ağırlıklar birebir aynı (fark 0,0)**.

**Kod "bozulacakmış gibi" okununca bulunan ve düzeltilenler.**
1. Drive'da yalnızca en yeni iki kayıt kalıyordu. Gece bozulan bir eğitim bütün sağlam kayıtların yerini alırdı. Artık her 600. adım kalıcı olarak saklanıyor.
2. Bozulan eğitim sürüp gidiyordu, Trainer'ın kaydı da NaN kayıpları gizliyor. Artık kayıp ya da gradyan sonlu değilse veya doğrulama kaybı en iyi değerinin 0,1 üstüne çıkarsa eğitim, kayıt yapmadan hatayla duruyor.
3. Tam sondaki tek bir Drive hatası sonucu kaybettirebilirdi. Kopyalama artık 20 dakikaya kadar yeniden deneniyor.

Not defteri ayrıca 75 GB'tan küçük kartı hemen geri veriyor. Bu, aynı gün Colab'da bir T4 ile çalıştı.

**Sınırlar.** Sıkıştırılmamış 9B modelin 80 GB'lık karttaki hızı ölçüldü, ama orada daha uzun süre eğitilmedi. Bu yüzden ana eğitim kendi haline bırakılmadan önce ilk 25 dakikası okunacak. G4'ün hızı ve ücreti ölçülmedi.

**Sırada.** Geliştirici ana eğitimi (r=64, 80 GB'lık A100 ya da G4) 2026-12-13'te onayladı; Colab böyle bir kart verince başlayacak.

## 033 · 40 GB ve üstü kartlar için tek eğitim ayarı ve eğitimden sonra tam rapor
**Tarih:** 2026-12-13 · **Aşama:** Eğitim, değerlendirme

**Neden.** Colab hep 40 GB'lık A100 ya da T4 verdi, 80 GB'lık kartı hiç vermedi. Geliştirici, 40 GB'lık kartın da kalite için en iyi biçimde dahil edilmesini istedi.

**Ayar.** Temel model sıkıştırılmadan kalıyor. Mikro grup 4'ten 2'ye iniyor, biriktirme 8'den 16'ya çıkıyor; yani her güncelleme yine 32 konuşma kullanıyor. 80 GB'lık kartta bu %2 daha yavaş (2.653 yerine 2.603 token/sn, günlük 028). Bütün kartlar aynı ayarı kullandığı için bir türde başlayan eğitim başka bir türde sürebilir. Yalnızca gradient checkpointing sınırı her kartta ölçülüyor; bu sınır bellekle süreyi takas eder, gradyanları değiştirmez. Bellek yine de yetmezse iş bu sınırı düşürüp son kayıttan devam ediyor. Süre sınırı 11 saatten 20 saate çıktı.

**Denetim (T08).** Yeni komut küçük modelle, ilk 9.000 konuşmayla ve 256 tokende kesilen metinlerle denendi: 150. adımdan sonra öldürülüp sürdürülen eğitim, hiç kesilmeyenle karşılaştırıldı. 266 adım, hepsi farklı 4.245 mikro grup, **son ağırlıklar birebir aynı (fark 0,0)**.

**Rapor.** Şimdiye kadar biten bir eğitimden geriye yalnızca kayıt dosyası kalıyordu. Eğitim defteri artık adaptör Drive'a güvenle yazıldıktan sonra devam ediyor:
- `scripts/measure_val.py`: 1.117 doğrulama satırının hepsinde, veri kaynağına göre kayıp ve sıradaki tokeni bilme oranı; hem temel model hem v0.2 için;
- `scripts/evaluate.py`: önceki üç modelin cevapladığı aynı 4.964 sınav sorusu ve 160 araç sorusu;
- `scripts/report_run.py`: öğrenme eğrileri, eğitimin sağlığı, veri dağılımı, %95 aralıklı ve eşleştirilmiş testli sınav sonuçları, çoktan seçmeli sınavların ve araç çağırma kararının karışıklık matrisleri, örnek cevaplar ve hatalar. Her grafik PNG ve SVG olarak, Türkçe ve İngilizce kaydediliyor; bütün sayılar `rapor.json` içinde.

Adımlar, defterin içindeki dosyalarla ve küçük modelle baştan sona çalıştırıldı; sınav adımı GSM8K sırasında bilerek öldürüldü, rapor yine de yazıldı. Bu adımlardaki bir hata eğitim sonucuna dokunamaz. İkinci bir defter, `5_rapor.ipynb`, aynı raporu GPU olmadan, eğitim sürerken de gösterir.

**Beceri testi.** Geliştirici, günlük 030'daki 329 soruyu onayladı. Sorular `scripts/run_sezgitest.py` içinde sağlama toplamıyla kilitlendi; önceki üç model şu anda Kaggle'da bunları cevaplıyor.

**Sınırlar.** Sıkıştırılmamış eğitim henüz gerçek bir 40 GB'lık kartta çalışmadı. Tahmini 32 GB sığmalı; 10–11 saatlik süre de tahmin. Önceki modeller T4'te çalıştı, v0.2 ise aynı 4 bit ayarıyla eğitim kartında çalışacak; 16 bit hesap kartlar arasında çok az farklı çıkabilir, bu yüzden birbirine yakın bir sonuç yayımlanmadan önce T4'te tekrarlanmalı.

**Sırada.** A100 (40 ya da 80 GB) veya G4'te ana eğitim. Kendi haline bırakılmadan önce ilk 25 dakikası okunacak.

## 034 · v0.2 eğitildi: araç çağırma çok daha iyi, fen biraz daha iyi, matematik aynı, A şıkkına kayma var
**Tarih:** 2026-12-14 · **Aşama:** Eğitim, değerlendirme

**Eğitim (S02).** Colab A100 80 GB, sıkıştırılmamış temel model, LoRA r=64, 121.600 konuşma, bir tur: 3.800 adım, 72.377.527 token, 8,57 saat, 2.346 token/sn, en çok 51,9 GB. Yeniden başlatma olmadı. Tarayıcının bağlantısı bir kez koptu, eğitim bundan etkilenmedi.

**Öğrenme.** Doğrulama kaybı (400 satır) 1,364'ten (adım 400) her ölçümde düşerek 1,1925'e (adım 3.600) indi ve 1,1929'da bitti. Sonda düzleşti, ezberleme belirtisi yok. Yaklaşık her 50 adımda görülen gradyan sıçramaları, uzunluğa göre gruplamanın bir araya getirdiği çok kısa konuşmalardan geliyor.

| 1.117 doğrulama satırının tümü | Ham Bilge | v0.2 |
|---|---|---|
| Kayıp | 1,698 | 1,256 |
| Sıradaki tokeni bilme | %60,3 | %67,6 |

**Sınavlar.** Bütün modellerde aynı sorular ve aynı 4 bit ayarı. v0.2 A100'de, diğerleri T4'te çalıştı.

| Sınav | Soru | Ham Bilge | v0.1 | **v0.2** | Mert-Bilge | v0.2, v0.1'e karşı |
|---|---|---|---|---|---|---|
| ARC | 1.172 | %52,4 | %60,1 | **%63,1** | %59,9 | +3,0, p = 0,014 |
| HellaSwag | 1.554 | %47,4 | %60,5 | %58,0 | **%68,7** | −2,4, p = 0,06 |
| PIQA | 1.838 | %62,2 | %70,3 | %69,6 | %70,8 | −0,7, p = 0,49 |
| GSM8K | 400 | %55,5 | %65,0 | %63,5 | %66,0 | −1,5, p = 0,63 |
| Kendi araç testimiz | 160 | %36,9 | %48,1 | **%69,4** | %41,9 | +21,2, p < 0,001 |

Mert-Bilge'ye karşı v0.2, ARC'de (p = 0,03) ve araçlarda (p < 0,001) daha iyi, HellaSwag'de (p < 0,001) daha kötü; PIQA ve GSM8K'de fark ayırt edilemiyor. p değerleri 15 karşılaştırma için düzeltilmedi; iki ARC sonucu böyle bir düzeltmeden sonra anlamlı kalmazdı.

**Bulgular.**
1. **Araç çağırma.** Bilgisi tam isteklerde 50'de 44 (v0.1: 43), iki çağrıda 15'te 13 (11), araç gerekmeyende 30'da 25 (11), sonuçtan sonra 15'te 14 (11). Tam isteklerdeki altı hatanın hepsi yanlış tarih.
2. **Eksik bilgiyi hâlâ uyduruyor.** Bilgisi eksik 50 isteğin 15'inde soruyor (v0.1: 1), 32'sinde ise aracı çağırıyor; örneğin 18.500 TL'yi "Kayıtlı Alıcı" adlı birine havale etmeye kalkıyor. Ana ölçü olan çiftlerde 50'de 15 (v0.1: 1, Mert-Bilge: 4). Çağrılar onaysız çalıştırılmamalı.
3. **Matematik gelişmedi,** oysa 6.803 çevrilmiş GSM8K eğitim problemi ve 4.133 başka matematik konuşması eklenmişti. 400 cevabın 13'ü sınıra kadar kendini tekrar ediyor ve 13'ü de yanlış.
4. **A şıkkına kayma.** v0.2, HellaSwag sorularının %49'unda (doğrusu %24) ve PIQA sorularının %65'inde (doğrusu %50) A'yı seçiyor. Eğitim verisi bunu açıklamıyor: cevap harfi okunabilen 2.662 örneğin 533'ünde doğru cevap A. HellaSwag'de modelin en olası ilk tokeni soruların yalnızca %61'inde bir harf (v0.1: %92, Mert-Bilge: %100); yani sınav onu vermek istemediği bir cevap biçimine zorluyor. HellaSwag sonucunun ne kadarının bu kaymadan geldiği bilinmiyor.

**Beceri testi, ilk bölüm (E05).** Ham Bilge, v0.1 ve Mert-Bilge, günlük 030'daki 329 soruyu Kaggle'da cevapladı. Otomatik denetimi olan 159 sorudan bütün denetimleri geçenler: ham Bilge 54, v0.1 99, Mert-Bilge 112 (v0.1 ile Mert-Bilge arası p = 0,04). v0.1 yedi cevabı bitiremedi. Bu, son puan değil; modellerin adı gizlenerek yapılacak puanlama henüz yapılmadı.

**Düzeltilen.** Raporun hız grafiği boştu: yalnızca ekrana yazılan kayıtta bulunan bir alanı okuyordu, testi de aynı yanlış adı kullanıyordu.

**Sınırlar.** Tek tohumla tek eğitim. v0.2, v0.1'den veri, veri miktarı ve LoRA boyutuyla ayrılıyor; bu yüzden hiçbir iyileşme bunlardan birine bağlanamaz. Yakın sonuçların T4'te tekrarı hâlâ yapılmadı.

**Sırada.** v0.2, 329 soruyu T4'te cevaplayacak. Şık kayması ayrıca denetlenecek: aynı HellaSwag soruları, şıkların yeri döndürülerek dört modele de sorulacak; resmî sonuç yukarıdaki olarak kalacak. Ardından geliştirici yayına karar verecek.

## 035 · Beceri testinin otomatik bölümü: v0.2, v0.1 ile aynı düzeyde ve Mert-Bilge'nin gerisinde; A100 sonuçları T4'te de geçerli
**Tarih:** 2026-12-14 · **Aşama:** Değerlendirme

**Çalışma (E06).** Kaggle, iki T4, günlük 034'teki adaptör (sağlama toplamı doğrulandı). Bir kartta kilitli 329 soru, diğerinde günlük 034'ün sınavları yeniden; çünkü önceki modeller T4'te ölçülmüştü.

**İki kartta da aynı sonuç.**

| Doğru | Soru | A100 | T4 | Farklı değerlendirilen soru |
|---|---|---|---|---|
| ARC | 1.172 | 739 | 739 | 2 |
| HellaSwag | 1.554 | 902 | 902 | 2 |
| PIQA | 1.838 | 1.280 | 1.278 | 8 |
| GSM8K | 400 | 254 | 259 | 9 |
| Kendi araç testimiz | 160 | 111 | 111 | 0 |

Günlük 034'ün hiçbir sonucu değişmiyor. Yayımlanacak sayılar T4'tekiler, çünkü böylece dört model de aynı kart türünde çalışmış oluyor (`docs/runs/v02_main/t4/`).

**Beceri testi.** Otomatik denetimi olan 159 sorudan bütün denetimleri geçenler:

| Ham Bilge | v0.1 | **v0.2** | Mert-Bilge |
|---|---|---|---|
| 54 | 99 | **98** | 112 |

- v0.2, v0.1'e karşı: 16 soru kazandı, 17 soru kaybetti, p = 1,0. **Altı kat veri ve daha büyük LoRA; kurala uyma, kod ve kısa akıl yürütmede ölçülebilir bir kazanç sağlamadı.**
- v0.2, Mert-Bilge'ye karşı: 9 kazandı, 23 kaybetti, p = 0,02.
- v0.2 de v0.1 gibi 7 cevabı bitiremiyor; Mert-Bilge hepsini bitiriyor.
- Hata örnekleri: konuşmada daha önce söylenen adı unutuyor, sorunun yasakladığı kütüphaneyi kullanıyor, Türkçe istendiği halde İngilizce cevap veriyor, yolcuların 2/7'si yerine 1/7'sini alıyor.

**Bu neyi söylemiyor.** Denetimler kuralları ve kısa sonuçları ölçüyor; açık uçlu bir cevabın ne kadar iyi, doğal ya da doğru olduğunu değil. 170 sorunun hiç otomatik denetimi yok. Kararı puanlama verecek.

**Puanlama.** `scripts/make_judging.py`, geliştirici için internetsiz çalışan bir sayfa üretiyor: dokuz gruptan 16 açık uçlu soru; v0.1, v0.2 ve Mert-Bilge'nin cevapları, toplam 48, karışık sırada ve adsız. Anahtar ayrı bir dosyada duruyor.

**Sınır.** Projeye yardım eden asistan, çalışmaları denetlerken bazı cevapları model adlarıyla birlikte gördü; bu yüzden kendi puanlaması tam kör sayılmaz. Geliştiricinin puanladığı bölüm bu nedenle daha önemli.

**Sırada.** Geliştirici 48 cevabı puanlayacak. Günlük 034'teki şık sırası denetimi yapılacak. Ardından yayın kararı.

## 036 · Geliştiricinin kör puanları: 16 açık uçlu soruda v0.1, v0.2 ve Mert-Bilge arasında ölçülebilir fark yok
**Tarih:** 2026-12-14 · **Aşama:** Değerlendirme

**Puanlama (E07).** Geliştirici 48 cevaba (16 açık uçlu soru, üç model) karışık sırada ve model adlarını görmeden 0, 1 ya da 2 puan verdi. Anahtar ancak sonra birleştirildi. Puanlar: `docs/runs/sezgitest/puan_gelistirici.json`.

| | v0.1 | **v0.2** | Mert-Bilge |
|---|---|---|---|
| Puan, 32 üzerinden | 21 | **19** | 23 |
| Tam puan | 9 | 7 | 10 |
| Yanlış | 4 | 4 | 3 |

v0.2, v0.1'e karşı: 2 soruda daha iyi, 3 soruda daha kötü, 11 soruda eşit (kesin işaret değiştirme testi, p = 0,75). Mert-Bilge'ye karşı: 1 daha iyi, 4 daha kötü, 11 eşit (p = 0,31).

**Yorum.** On altı soru yalnızca çok büyük farkları gösterebilir; bunlar öyle değil. v0.2'nin açık uçlu cevapları v0.1'den daha iyi yazdığına dair bir belirti yok.

**v0.2 nelerden puan kaybetti?**
- Tekrar: kayıtlarda buzdolabı olmadığını buluyor, sonra aynı ürünleri bitmeden sıralıyor.
- "Yarışmayı kim kazandı?" sorusuna, hangi yarışma olduğunu sormak yerine soruyu tekrarlayarak cevap veriyor.
- Mantık: bazı güllerin çabuk solmak zorunda olduğu sonucuna varıyor. Mert-Bilge de aynı hatayı yapıyor.
- Üç model de iki soruda başarısız: üşüyen misafirin imasını anlamak ve "Kolay gelsin"i doğal İngilizceye çevirmek.

**Günlük 034–036'nın ortak sonucu.** v0.2'nin kanıtlanmış kazancı araç çağırma, fen sorularında da küçük bir artış. Sohbet, kurala uyma ve matematik v0.1 düzeyinde. "Her konuda en iyi Türkçe Bilge" yanlış bir iddia olurdu.

**Sınır.** Tek yargıç, tek örneklem. Diğer cevaplar henüz puanlanmadı.

**Sırada.** Geliştirici karar verecek: v0.2'yi bu sonuçlarla olduğu gibi yayımlamak ya da önce tekrara ve uydurulan değerlere karşı kısa bir düzeltme eğitimi denemek.

## 037 · Yeni Mert-Bilge (Kıvılcım) ARC ve HellaSwag'da v0.2'nin önünde, v0.2 araç kullanmada önde; farkın bir bölümü cevap biçiminden
**Tarih:** 2026-12-14 · **Aşama:** Değerlendirme, veri incelemesi

**Neden?** Mert-Bilge'nin adı `merterbak/Kivilcim-Bilge-9B-Instruct-TR` oldu ve 2026-12-13'te yeni ağırlıklar yüklendi. Model kartına göre 200.233 konuşma, iki tur ve 1.957 çiftle tercih eğitimi (DPO) kullanılmış. Günlük 036'ya kadarki bütün "Mert-Bilge" sonuçları eski sürüme ait.

**Çalışma (E08).** Kaggle, iki T4, sürüm `18219d3c`, kendi sohbet şablonu, v0.2 ile aynı sorular ve aynı 4 bit ayarı. Karşılaştırma: `scripts/compare_rival.py`, `docs/runs/kivilcim/comparison.json`.

| Test | Soru | **v0.2** | Mert-Bilge, eski | Kıvılcım | Kıvılcım, v0.2'ye karşı |
|---|---|---|---|---|---|
| ARC | 1.172 | %63,1 | %59,9 | **%69,4** | +6,3, p < 0,001 |
| HellaSwag | 1.554 | %58,0 | %68,7 | **%68,3** | +10,3, p < 0,001 |
| PIQA | 1.838 | %69,5 | %70,8 | %69,0 | −0,5, p = 0,64 |
| GSM8K | 400 | %64,8 | %66,0 | %68,2 | +3,5, p = 0,14 |
| Kendi araç testimiz | 160 | **%69,4** | %41,9 | %43,8 | −25,6, p < 0,001 |
| Beceri testi, otomatik bölüm | 159 | 98 | 112 | 103 | 23 kazandı, 18 kaybetti, p = 0,53 |

**Araçlar ayrıntılı** (v0.2 / Kıvılcım): eksiksiz istek 50'de 44 / 20, eksik bilgi 50'de 15 / 20, iki çağrı 15'te 13 / 0, araç gerekmeyen 30'da 25 / 27, sonuç geldikten sonra 15'te 14 / 3, çiftler 50'de 15 / 4.

**ARC farkı nereden geliyor?** Soru "Yalnızca doğru seçeneğin harfini yaz" diye bitiyor. 1.172 ARC sorusunun 413'ünde v0.2'nin en olası ilk parçası harf değil; Kıvılcım'da her zaman harf.

| ARC soruları | Sayı | v0.2 | Kıvılcım |
|---|---|---|---|
| v0.2 harfle başlamak istiyor | 759 | %70,4 | %72,1 |
| v0.2 başka bir şeyle başlamak istiyor | 413 | %49,6 | %64,4 |

İki model arasındaki 74 soruluk farkın yaklaşık 61'i ikinci grupta. HellaSwag'da bu, 160 sorunun yaklaşık 87'si. Yani v0.2 cevap biçimiyle ilgili talimata sık sık uymuyor, test de onu harf seçmeye zorluyor. Bu bir varsayım, kanıt değil: bu sorular Kıvılcım için de daha zor ve v0.2'nin onun yerine ne yazacağını henüz kimse okumadı.

**v0.2 eğitim verisinin incelenmesi.**
- *Tekrar.* Yaklaşık 303.000 cevaptan 354'ü işaretlendi. Bakılan örneklerin çoğu yerindeydi (şarkı, tablo, kod); sonunda noktalama olmayan örnek cevaplar da tamdı. Döngüleri veri açıklamıyor.
- *Eksik bilgi.* Yaklaşık 11.200 araç konuşması hemen çağrı yapıyor; yaklaşık 1.103'ü önce eksik bilgiyi soruyor. Soran örnekler var, ama on birde bir. Bu projede daha önce söylenen "hiç yok" ifadesi yanlıştı: yalnızca tek kaynağa bakılmıştı.

**Sonuç.** Satır silmenin ya da aynı türden veri eklemenin işe yaraması beklenmiyor. Sıradaki deneme, v0.2'nin kendi cevaplarıyla tercih eğitimi: bir soruya birkaç cevap, doğru ile yanlış otomatik denetimlerle ayrılacak.

**Dürüstlük açısından sonucu.** Plan artık ARC, HellaSwag, araç testi ve beceri testinde görülen hatalara göre kuruluyor. Bu testlerin soruları eğitime girmiyor, ama sonraki sürüm için el değmemiş test de sayılmazlar. Bu, sonuçlarla birlikte yazılacak ve şimdiye kadar kullanılmamış bir test eklenecek.

**Sınırlar.** p değerleri karşılaştırma sayısına göre düzeltilmedi. Kıvılcım'ın açık uçlu cevapları puanlanmadı.

**Sırada.** Tercih verisi için soru havuzu; eğitimden önce sayılar ve örneklerle geliştiricinin onayına sunulacak.

## 038 · Tercih eğitiminin soru havuzu: cevabını bir programın denetleyebildiği 5.000 soru
**Tarih:** 2026-12-14 · **Aşama:** Veri

**Amaç.** v0.2 her soruya birkaç cevap yazacak, otomatik denetimler doğruyu yanlıştan ayıracak. Bu adımda (D14) yalnızca sorular toplandı. Henüz cevap üretilmedi, eğitim yapılmadı.

| Tür | Soru | Doğru sayılma ölçütü |
|---|---|---|
| Matematik (çevrilmiş GSM8K eğitim soruları) | 900 | bilinen son sayı |
| Cevabın biçimiyle ilgili kurallar | 1.200 | kurala uyulması (13 tür, beceri testinin kodu) |
| Kural ilk mesajda, soru sonra | 250 | aynısı |
| İlk mesajdaki bilginin sonradan sorulması | 150 | bilginin cevapta geçmesi |
| Çoktan seçmeli, yalnızca harf isteniyor | 600 | tek ve doğru harf |
| Bütün bilgileri tam araç isteği | 500 | doğru araç, istekteki değerler |
| Bilgisi eksik araç isteği | 600 | çağrı yapmadan sorması |
| Araç tanımlı ama gerekmiyor | 300 | çağrı yapmaması |
| Sıradan sorular | 500 | sonsuz tekrara düşmeden bitmesi |

**Kaynaklar.** v0.2'nin eğitim havuzu ve EuroMultiSynth'in şimdiye kadar kullanılmamış soruları. Doğrulama satırları kullanılmadı. Bir sınavla uzun kelime dizileri, araç testi ya da beceri testiyle art arda yedi kelime paylaşan sorular çıkarılıyor (2 soru). Sayılar: `docs/data_pref_prompts.json`, betik: `scripts/build_pref_prompts.py`.

**İlk taslak okunduktan sonra düzeltilenler.**
- Yalnızca onay gerektiren istekler "eksik bilgi" sayılmıştı. Artık sonraki çağrının, ancak ikinci mesajda geçen zorunlu bir değer kullanması gerekiyor: 1.402 yerine 783 aday.
- EuroMultiSynth'in kullanılmamış sorularının yaklaşık %70'i İstanbul'dan söz ediyor. Artık en fazla sekiz sorudan biri öyle.
- Bazı sorularda iki ayrı oturulan şehir geçiyordu. Bunlar çıkarıldı.

**Sınırlar.**
- Kural türleri beceri testindekilere benziyor ve aynı denetim kodunu kullanıyor. Sorular farklı, ama oradaki bir kazancın bir bölümü aynı tür görevde alıştırma yapmaktan gelecek.
- Doğru harfler ve örnek cevaplar eğitim verisinden geliyor; birkaçı yanlış olabilir.
- Denetimler, açık uçlu cevapların üslubu ya da doğruluğu hakkında bir şey söylemiyor.
- Kod eksik: havuzda henüz testli Türkçe programlama sorusu yok.

**Sırada.** Geliştirici örneklere bakacak. Onaydan sonra v0.2 cevapları Kaggle'da yazacak; oluşan çiftler eğitimden önce yeniden gösterilecek.

## 039 · v0.3, kendi cevaplarıyla tercih eğitimi: iki tur araç çağırmayı bozdu, dengeli üçüncü tur yayın şartlarını sağlıyor
**Tarih:** 2026-12-15 · **Aşama:** Veri, eğitim, değerlendirme

**Amaç.** v0.2'yi, 038'deki sorulara verdiği kendi cevaplarıyla tercih eğitimi (DPO) yaparak düzeltmek. Hedef, v0.2'nin araç çağırmadaki üstünlüğünü kaybetmeden Kıvılcım'ı geçmekti.

**Cevaplar (Kaggle, iki T4, nf4).** v0.2 her soruya bir açgözlü (greedy) ve birkaç örneklenmiş cevap yazdı. Doğru cevabı olmayan sorular için ardından yardımlı ikinci bir tur yapıldı: kural tekrarlandı ya da açıkça söylendi. Bu turda 10.632 cevap, 1.385.605 token üretildi; 0 hata, 133 dakika. Yardımla yazılmış bir cevap yalnızca seçilen taraf olabiliyor ve asıl soruya göre değerlendiriliyor (bağlam damıtma).

**Örnekler okunurken bulunan puanlayıcı hataları.** Her biri `scripts/score_pref.py` içinde düzeltildi ve testle güvenceye alındı.
- 81 yardımlı cevap hâlâ istekten söz ediyordu ("Yeni cevap:", "isteğiniz doğrultusunda düzenledim"). 127 cevap, kuralın istediği ifadeden başka bir şey değildi. İkisi de artık "emin değil" sayılıyor. Çift sayısı 3.047'den 2.986'ya indi.
- "JSON ile cevap ver" sorularındaki 161 seçilen cevabın 151'i JSON'u kod bloğuna koymuştu. Blok yalnızca içi çözümlenebiliyorsa kaldırılıyor (85 cevap). İlk sürüm, birden fazla JSON değeri içeren 4 cevabı bozmuştu; eğitimden önce düzeltildi.
- Çağrı yapmadan bir işlem yaptığını söyleyen ("kaydettim") ya da yer tutucu bırakan ("[belirtilmedi]") araç cevapları "emin değil" sayılıyor. "Araç gerekmiyor" grubunda seçilen bir cevap yanlıştı, çünkü uygun bir araç vardı.
- Bir kural sorusundan en fazla bir çift kuruluyor.

**Dışarıdan bir rapor, geliştiriciyle birlikte okundu.** Kabul edilenler: kod blokları, çelişkili araç cevabı, yer tutucular ve yanlış beyanlar, cevap boyunun izlenmesi. Reddedilenler: küçük grupların üç-beş kat çoğaltılması (aşırı öğrenme riski) ve 5e-7 öğrenme oranı (bu öneri tam ince ayar için; burada LoRA kullanılıyor).

**İlk eğitim (v03 koşusu, Colab A100 80 GB).** Referans olarak v0.2 alındı. Ayarlar: beta 0,1, lr 1e-5, bir tur, SFT ağırlığı 0,1. Veri: 2.356 çift, 232 tutulan çift. 148 adım, 0,33 saat sürdü. Tutulan çiftlerin %85–91'inde model referansa göre iyileşti.

**491 tutulan soruyla kayıt seçimi (Kaggle T4, nf4, açgözlü).**

| Grup | v0.2 | adım 74 | adım 111 | adım 148 |
|---|---|---|---|---|
| Kurallar | 5 | 78 | 78 | 76 |
| Yalnızca harf | 17 | 57 | 58 | 57 |
| Kuralı koruma | 8 | 14 | 15 | 15 |
| Hatırlama | 5 | 10 | 10 | 10 |
| Eksik bilgiyi sorma | 19 | 47 | 48 | 48 |
| Araç gerekmiyor | 32 | 35 | 35 | 35 |
| Açık uçlu | 45 | 46 | 46 | 46 |
| Matematik | 68 | 64 | 62 | 63 |
| **Araç çağrısı, istek eksiksiz** | **42** | **10** | **12** | **12** |
| 491 sorunun toplamı | 241 | 361 | 364 | 362 |

**Araç çağrıları neden çöktü.** 178 çift "çağırma, sor" öğretiyordu (eksik bilgi, araç gerekmiyor); "istek eksiksizse çağır" öğreten çift yalnızca 41'di. Adım 111'in 37 hatasının 30'unda, her şey verildiği hâlde soru sordu. Çiftler dengesizdi ve tutulan kayıp bunu göstermedi: kayıp çiftleri ölçüyor, çiftlerin dışında kalan davranışı ölçmüyor. Bu koşu yayınlanmayacak.

**Kendi hataları üzerinde ikinci tur (yinelemeli DPO).** Adım 111, araç çağrısı ve matematik gruplarının 1.264 eğitim sorusunu cevapladı (tutulan soru yok):

| | Doğru | Yanlış | Emin değil | v0.2'nin doğrusu yok |
|---|---|---|---|---|
| Araç çağrısı (451) | 83 | 312 | 56 | 19 |
| Matematik (813) | 553 | 228 | 32 | 70 |

Her yanlış cevap reddedilen taraf oldu; seçilen taraf, v0.2'nin aynı soruya verdiği kendi doğru cevabı (boyca en yakını). Böylece 293 yeni araç ve 158 yeni matematik çifti oluştu: toplam 2.807 çift. 232 tutulan çift değişmedi. "Çağır" çiftleri artık 334, "sor" çiftleri 178. Boylar dengeli (matematikte ortanca 246'ya 245 karakter). Betik: `scripts/fix_pairs.py`, rapor: `docs/data_pref_fix_pairs.json`. Çiftler geliştiriciye gösterildi ve onaylandı.

**İkinci eğitimden önce yazılan kural.** Dört kaydın hepsi 491 tutulan soruyu cevaplıyor. Bir kayıt, ancak hiçbir grupta v0.2'nin ikiden fazla doğru gerisine düşmüyorsa uygun sayılıyor; uygunlar arasında en çok doğrusu olan seçiliyor. Uygun kayıt yoksa hiçbir şey yayınlanmıyor. Kural, ilk koşunun sonuçları üzerinde denendi: üç kaydın hepsini reddediyor, v0.2'yi kabul ediyor.

**İkinci eğitimden önce kural sıkılaştırıldı.** Başta yalnızca araç çağrısı (49'da 40) ve matematik (87'de 66) denetleniyordu. Geliştirici, bir şey düzeltilirken başka bir şeyin asla bozulmamasını istedi. Kural şöyle oldu: hiçbir grup v0.2'nin ikiden fazla doğru gerisine düşemez ve bütün kayıtlar karşılaştırılır. Bu karar koşudan önce verildi.

**İkinci eğitim (v03b koşusu, Colab A100), aynı ayarlarla.** 2.807 çift, 176 adım, 0,39 saat. Seçim aynı 491 soruyla yapıldı (A100, nf4, açgözlü):

| Grup | v0.2 | adım 44 | adım 88 | adım 132 | adım 176 |
|---|---|---|---|---|---|
| Kurallar | 5 | 79 | 76 | 76 | 76 |
| Yalnızca harf | 17 | 56 | 56 | 58 | 58 |
| Kuralı koruma | 8 | 10 | 13 | 14 | 13 |
| Hatırlama | 5 | 10 | 10 | 11 | 10 |
| Matematik | 68 | 64 | 66 | 68 | 69 |
| Araç çağrısı, istek eksiksiz | 42 | 42 | 43 | 44 | 44 |
| Açık uçlu | 45 | 46 | 45 | 46 | 46 |
| Araç gerekmiyor | 32 | 28 | 22 | 29 | 29 |
| **Eksik bilgiyi sorma** | **19** | **3** | **2** | **12** | **12** |
| 491 sorunun toplamı | 241 | 338 | 333 | 358 | 357 |

Araç çağrısı ve matematik geri geldi, ilk koşunun kazanımları da kaldı. Ama sarkaç bu kez öbür yöne gitti. Bir değer eksikken adım 176, 51 sorunun 14'ünde o değeri uyduruyor (v0.2: 10), 12'sinde soruyor (v0.2: 19). Hiçbir kayıt kuralı geçemedi; bu yüzden test çalışmadı ve hiçbir şey yayınlanmadı.

**İkinci kez ne yanlış gitti.** 293 yeni çiftin hepsi çağırma yönüne itiyordu, karşı yöne iten hiç çift yoktu. Sorular yalnızca aracın zorunlu alanlarına göre "eksiksiz" sayılmıştı. Bazıları gerçekte eksiksiz değildi ("civarda pizzacı" sorusunda yer yok); bu yüzden orada sormak bazen daha iyi cevaptı. Bu zayıflık fark edilmiş ama küçük sayılmıştı. Bu bir hataydı: bir yönü düzelten tur, karşı yön için de çift içermeli.

**Üçüncü tur (v03c koşusu): yalnızca dengeli araç çiftleri.** Adım 176, üç araç grubunun 1.265 eğitim sorusunu cevapladı (Kaggle, iki T4):

| | Doğru | Yanlış | Emin değil |
|---|---|---|---|
| İstek eksiksiz (451) | 414 | 7 | 30 |
| Bilgi eksik (549) | 160 | 106 (103'ünde değer uyduruyor) | 283 |
| Araç gerekmiyor (265) | 214 | 44 | 7 |

- Çağırmaktan uzaklaştıran çiftler: 197. Bunlar adım 176'nın 128 eksik bilgi hatası ve 35 gereksiz çağrısı (her biri v0.2'nin doğru bir cevabına karşı) ile ilk turdan aynı türde 34 çift. Eksik bilgi sorularının 36'sında v0.2'nin yardımsız doğru cevabı yoktu; ilk turdaki gibi yardımla yazılmış doğru cevap seçildi.
- Çağırmaya yönelten çiftler: 197. Bunlar adım 176'nın 3 hatası ve ikinci turun 194 çağrı çifti.
- Başka gruplardan çift yok. Koşu adım 176'dan devam ediyor ve referans da adım 176; hiçbir çiftin dokunmadığı grupların kıpırdaması için bir neden yok.
- 394 çift, 25 adım, 0,08 saat, yaklaşık bir işlem birimi. Betik: `scripts/tool_pairs.py`, rapor: `docs/data_pref_tool_pairs.json`.
- 16 tutulan araç çiftinde, modelin referansı geçtiği çiftlerin payı %31'den (adım 6) %75'e (adım 19) ve %62'ye (adım 25) çıktı.

**Seçim ve testler Kaggle'a (T4) taşındı.** İşlem birimi azalmıştı, ayrıca v0.2 ve Kıvılcım da T4'te ölçülmüştü. Dört kaydın hepsi ve adım 176, 491 tutulan soruyu cevaplıyor. Kural değişmedi.

**Testlerden önce yazılan yayın şartları.** Seçilen kayıt ancak şu şartlarla yayınlanır:
- araç testi v0.2'nin (69,4) anlamlı biçimde altında değilse;
- ARC, HellaSwag, PIQA ve GSM8K v0.2'nin anlamlı biçimde altında değilse;
- beceri testi en az v0.2'nin 159'da 98'i ise.

Kıvılcım'ı geçmek bir şart değil; kart, Kıvılcım'ın önde olduğu yerler dahil ölçüleni yazar.

**Seçim (Kaggle, iki T4, 2,0 saat).** 491 tutulan soruda doğru cevaplar:

| Grup | v0.2 | v03b adım 176 | adım 6 | adım 12 | adım 19 | adım 25 |
|---|---|---|---|---|---|---|
| Kurallar | 5 | 75 | 76 | 78 | 80 | 80 |
| Yalnızca harf | 17 | 58 | 58 | 58 | 58 | 58 |
| Kuralı koruma | 8 | 13 | 14 | 13 | 14 | 13 |
| Hatırlama | 5 | 10 | 10 | 10 | 10 | 10 |
| Matematik | 68 | 71 | 68 | 69 | 70 | 70 |
| Araç çağrısı, istek eksiksiz | 42 | 44 | 42 | 43 | 42 | 41 |
| Açık uçlu | 45 | 46 | 46 | 46 | 46 | 46 |
| Araç gerekmiyor | 32 | 29 | 32 | 32 | 32 | 32 |
| **Eksik bilgiyi sorma** | **19** | **12** | **10** | **12** | **22** | **24** |
| 491 sorunun toplamı | 241 | 358 | 356 | 361 | 374 | 374 |

Dengeli tur, ikinci turun bozduğunu ilkinin kazancını geri almadan düzeltti. Eksik bilgiyi sorma 12'den 24'e çıktı, v0.2'nin 19'unun üstüne geçti; orada yanlış sayılan cevaplar 15'ten 4'e düştü. İlk koşu burada 48'e ulaşmıştı, ama yalnızca artık çağırmadığı için; bu tur, çağırmayı sürdürerek bunun yarısına ulaşıyor. Gereksiz çağrılar v0.2 düzeyine döndü; eksiksiz isteklerde çağrı üç kaybetti (44'ten 41'e, pay içinde). Adım 19 ve 25 kuralı sağlıyor ve 374'te eşit. Kural eşitlikte sonraki adımı seçiyor; bu yüzden **adım 25** seçildi (sha256 a3be1597ee9b3984…). Adım 176 T4'te 358, A100'de 357 aldı: iki kart birkaç cevap farklı veriyor; bu yüzden aşağıda karşılaştırılan her model T4'te ölçüldü. Seçilen kayıt bütün testlere T4'te giriyor ve GGUF'a çevriliyor.

**Adım 25'in testleri (E09, Kaggle, iki T4, 1,0 saat).** v0.2 ve Kıvılcım ile aynı sorular, ayarlar ve kütüphane sürümleri. Betik: `scripts/compare_v03.py`, sonuçlar: `docs/runs/v03_main/`.

| Test | Soru | v0.2 | **v0.3** | Kıvılcım | v0.3, v0.2'ye karşı | v0.3, Kıvılcım'a karşı |
|---|---|---|---|---|---|---|
| ARC | 1.172 | %63,1 | **%69,3** | %69,4 | +6,2, p < 0,001 | −0,1, p = 1,0 |
| HellaSwag | 1.554 | %58,0 | %60,5 | **%68,3** | +2,4, p = 0,005 | −7,9, p < 0,001 |
| PIQA | 1.838 | %69,5 | **%73,2** | %69,0 | +3,7, p < 0,001 | +4,2, p < 0,001 |
| GSM8K | 400 | %64,8 | %61,5 | **%68,2** | −3,2, p = 0,09 | −6,8, p = 0,004 |
| Kendi araç testimiz | 160 | **%69,4** | %67,5 | %43,8 | −1,9, p = 0,61 | +23,8, p < 0,001 |
| Beceri testi, otomatik kısım | 159 | 98 | 99 | **103** | 10 kazanılan, 9 kaybedilen, p = 1,0 | 18 kazanılan, 22 kaybedilen, p = 0,64 |

**Yayın şartlarının hepsi sağlandı.** Hiçbir test v0.2'nin anlamlı biçimde altında değil; beceri testi 159'da 99. Yayın kararını geliştirici verir.

**Bulgular.**
1. **Asıl kazanç cevap biçiminde.** v0.3, ARC ve HellaSwag'deki her cevaba bir harfle başlıyor (v0.2: soruların %65'i ve %60'ı). Bu, 037'deki varsayımı destekliyor. Kıvılcım ile ARC farkı kapandı; PIQA'da v0.3 ikisinin de önünde.
2. **HellaSwag'de Kıvılcım'ın açıkça gerisinde.** A şıkkına eğilim sürüyor: v0.3 soruların %51'inde A'yı seçiyor (v0.2: %49, Kıvılcım: %40).
3. **Matematik biraz düştü.** GSM8K'de 400'de 246, v0.2'de 259: 31 soru kaybedildi, 18 kazanıldı; fark anlamlı değil. Uzunluk sınırına kadar giden cevaplar 13'ten 20'ye çıktı. Seçimdeki tutulan matematik sorularında matematik korunmuştu (68'den 70'e), yani seçim bunu görmedi.
4. **Araçtaki kazanç bağımsız araç testine taşınmadı.** Ayrılmış tercih sorularında eksik bilgiyi sorma 19'dan 24'e çıktı. Başka araçlar ve ifadelerle ayrıca yazılmış araç testinde ise 50'de 14 (v0.2: 15), araç gerekmiyor 30'da 23 (v0.2: 25), çiftler 50'de 13 (v0.2: 15). Tur, genel bir davranıştan çok kendi soru havuzunun davranışını öğretti. Eksik değeri uydurmak en büyük zayıflık olarak kalıyor.
5. **Beceri testi aynı düzeyde.** 98'e karşı 99; 9 cevap bitmedi (v0.2: 7, Kıvılcım: 3).

**Sınırlar.**
- Hatırlama soruları yalnızca iki kalıptan üretildi.
- Puanlayıcı bir çağrının yalnızca zorunlu değerlerine bakıyor. Bazı seçilen araç cevapları, yer gibi bir bilgi eksik olduğu hâlde çağrı yapıyor ("civarda pizzacı").
- Tutulan sorular eğitim sorularıyla aynı havuzdan geliyor. Bu yüzden genellemeyi değil, eğitilen davranışı ölçüyorlar. 4. bulgu bu farkı gösteriyor.
- v0.3'ün açık uçlu cevapları puanlanmadı.
- 037'de söz verilen, şimdiye kadar kullanılmamış sınav henüz eklenmedi.
- Her tur için tek koşu, tek tohum.

**GGUF (Kaggle CPU, v0.2 ile aynı llama.cpp sürümü).** Birleştirme, 252 katmanın hepsinde yuvarlama dışında temel model + adaptöre eşit (f16'da 473 konumun 473'ünde aynı en olası belirteç). İki dosyanın tokenizer'ı 4 metnin 4'ünde asıl tokenizer ile aynı. Q4_K_M dosyası "Sen kimsin?" sorusuna "Ben Sezgi … Abdullah Doğan tarafından eğitilmiş bir yapay zeka asistanıyım" diye cevap veriyor.

| Dosya | Boyut | sha256 |
|---|---|---|
| Sezgi-Bilge-9B-v0.3-Q8_0.gguf | 9,6 GB | `735402b077901637…` |
| Sezgi-Bilge-9B-v0.3-Q4_K_M.gguf | 5,5 GB | `c9a67a0af3cb9063…` |

GGUF dosyaları testlerden geçirilmedi; yukarıdaki testler adaptörü 4 bit NF4 ile kullandı.

**Birleştirilmiş bf16 ağırlıklar (Kaggle CPU, `sezgi-v03-birlesik` işi).** Aynı birleştirme denetimi geçiyor; bf16'ya yuvarlama, 473 konumun 3'ünde en olası belirteci değiştiriyor (ortalama KL 0,00004). Dört dosyada 17 GB, sohbet şablonu ve tekrar cezası 1,0 ile. Yayına kadar Kaggle'da gizli çıktı olarak kalıyor.

**Hugging Face'e yükleme (2026-12-16, `sezgi-v03-yukleme` işi).** Geliştiricinin onayıyla iki gizli depo açıldı ve her biri tek bir commit ile dolduruldu: birinde birleştirilmiş bf16 ağırlıklar, `lora/` altında LoRA adaptörü ve model kartları; diğerinde iki GGUF dosyası ve kartı. Her büyük dosya yüklemeden önce yukarıdaki özetlerle karşılaştırıldı, yüklemeden sonra da Hugging Face'in kaydettiği özetlerle yeniden karşılaştırıldı: 6/6 ve 2/2 aynı. Token bir Kaggle gizli değişkeninden geldi ve kayıtta görünmüyor. Ardından geliştirici Hugging Face hesap adını `AbdullahProgrammerX` iken `abdullahdogan` olarak değiştirdi. Depolar da onunla birlikte taşındı; yeni adları `abdullahdogan/Sezgi-Bilge-9B-Instruct-TR` ve `abdullahdogan/Sezgi-Bilge-9B-Instruct-TR-GGUF`. Kartlar yeni bağlantılarla güncellendi (`sezgi-v03-kartlar` işi, yalnızca kartlar). İki depo da yayına kadar gizli kalıyor.

**Sonraki adım.** Yayın gününe geliştirici karar verir; GitHub ve Hugging Face aynı gün herkese açılır.

---

## 040 · Türkçe araç testi yayına hazırlandı: 640 kararın 640'ında bizimkiyle aynı sonucu veren bağımsız bir puanlayıcı
**Tarih:** 2026-12-16 · **Aşama:** Değerlendirme

**Soru.** Günlük 019'daki Türkçe araç testi, başkaları kendi modelleriyle çalıştırabilsin ve aynı cevaplar için bizimle aynı sayıları alsın diye yayımlanabilir mi?

**Paket** (`scripts/build_tooltr_release.py`, kart `docs/TOOLTR_CARD.md`, puanlayıcı `eval/tooltr/score.py`). Ad `turkish-tool-calling-test`, lisans CC BY 4.0; ikisini de geliştirici seçti.
- Her satırda konuşma, modelin kendi sohbet şablonu için standart biçimde (`messages`, `tools`) ve testlerimizdeki mesajların tam aynısı olarak (`prompt`) var.
- `expected`, doğru davranışın çağrı mı, soru mu, cevap mı olduğunu; çağrıları ya da anahtar kelimeleri söyler.
- İç içe alanlar JSON metni olarak duruyor; değer türleri satırdan satıra değiştiği için veri seti görüntüleyicisi her sütunda tek tür istiyor.
- Puanlayıcı yalnızca Python'un standart kütüphanesini kullanıyor.

**Denetimler.**
| Denetim | Sonuç |
|---|---|
| Soruların otomatik denetimi: sunulan araç, zorunlu ve fazla alanlar, belirtilen güne göre tarihler (14 Ekim 2026 Çarşamba), her çiftte aynı araçlar | 160 soruda 0 sorun |
| Herkese açık puanlayıcı ile `bilgetr/tooltr.py`, temel model, v0.2, v0.3 ve Kıvılcım'ın kayıtlı cevaplarında | 640 kararın 640'ı aynı; yayımlananla aynı %36,9 / 69,4 / 67,5 / 43,8 |
| Sezgi'nin sohbet şablonuyla işlenen standart biçim ile `prompt` alanı | 160'ta 160 aynı |

Kartın ilk taslağında, en iyi modelin bile eksik isteklerin üçte birinden azında sorduğu yazıyordu. Bu yanlıştı: temel model hiç çağrı yapmadığı için 50'de 30 soruyor. Kart artık iki davranışı ayrı anlatıyor.

**Soruların okunması.** `missing`, `none` ve `followup` soruları bir kez daha okundu. Bir ifade biraz yapay (p08-missing). Hiçbir soru değiştirilmedi.

**Sınırlar.** Sorular bir yapay zekâ asistanıyla taslak olarak yazıldı (günlük 019). Kart bunu söylüyor; geliştiricinin gözden geçirme cümlesi karttaki yer tutucunun yerine geçmeden paket betiği yayın dosyalarını üretmiyor.

**Geliştiricinin gözden geçirmesi (2026-12-16).** Geliştirici 160 sorunun hepsini, ikinci bir yapay zekâ aracının raporunu kontrol listesi olarak kullanarak okudu. Raporun puanlayıcıyla ilgili maddeleri zaten karşılanıyordu: Türkçe karakterler ve büyük/küçük harf düzleştiriliyor ("doğalgaz" = "dogalgaz"), şema da faizin yüzde olduğunu söylüyor. Bir araç açıklamasına "eksikse sor" yazma önerisi reddedildi, çünkü cevabı ele verirdi. Beş istek biraz yapay duruyor (p08, p10, p40, p44, n08); geliştirici, yayımlanan sayılar tam bu sorulara ait olsun diye hiçbir soruyu değiştirmemeye karar verdi (sürüm 1.0).

**Yayımlandı:** 2026-12-16, [abdullahdogan/turkish-tool-calling-test](https://huggingface.co/datasets/abdullahdogan/turkish-tool-calling-test) (`sezgi-arac-testi-yukleme` işi). Gizli olarak açıldı, üç dosya bayt bayt geri okundu, ardından geliştirici herkese açtı; veri seti görüntüleyicisi 160 satırın hepsini okuyor. Model kartları ona bağlantı veriyor.
