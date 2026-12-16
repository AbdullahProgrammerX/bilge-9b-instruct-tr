# Sezgi-Bilge-9B-Instruct-TR v0.3

![Sezgi-Bilge-9B-Instruct-TR](../assets/banner.png)

[English](../MODEL_CARD.md)

Sezgi, Türkçe sohbet ve araç çağırma asistanıdır. Abdullah Doğan tarafından, TÜBİTAK BİLGEM'in açık temel modeli [Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base) üzerinde ince ayarla geliştirildi. Doğrudan cevap verir; ayrı bir düşünme bölümü yazmaz.

Başarısız denemeler dahil her adım iki dilli bir araştırma günlüğünde kayıtlı: [Türkçe](https://github.com/AbdullahProgrammerX/bilge-9b-instruct-tr/blob/main/docs/tr/ARASTIRMA_GUNLUGU.md), [English](https://github.com/AbdullahProgrammerX/bilge-9b-instruct-tr/blob/main/docs/RESEARCH_LOG.md). Kod: [GitHub](https://github.com/AbdullahProgrammerX/bilge-9b-instruct-tr).

## v0.3 nedir

v0.3, v0.2'nin üzerine v0.2'nin kendi cevaplarıyla yapılmış bir tercih eğitimidir (DPO). Her cevabı bir program denetledi (kurala uyulmuş mu, sayı doğru mu, araç çağrısı doğru değerlerle mi yapılmış yoksa değer uydurulmuş mu). Doğru cevap seçilen, yanlış cevap reddedilen taraf oldu.

v0.3, v0.2'ye göre ARC, HellaSwag ve PIQA'da açıkça daha iyi; bunun büyük bölümü, çoktan seçmeli sorulara artık istendiği gibi harfle cevap vermesinden geliyor. Araç çağırmada v0.2'nin Kıvılcım'a karşı büyük üstünlüğünü koruyor. Araçlarda ve beceri testinde v0.2 ile aynı düzeyde, matematikte biraz geride (anlamlı değil). Kıvılcım HellaSwag ve GSM8K'de hâlâ önde.

## Sonuçlar

Bütün modeller aynı biçimde çalıştırıldı: Kaggle T4, 4 bit NF4, açgözlü çözümleme, tekrar cezası 1,0, aynı sorular. p değerleri v0.2'ye karşı eşleştirilmiş testlerden geliyor ve karşılaştırma sayısı için düzeltilmedi.

| Test | Soru | Temel | v0.2 | **v0.3** | Kıvılcım | v0.3, v0.2'ye karşı |
|---|---|---|---|---|---|---|
| ARC-TR | 1.172 | %52,4 | %63,1 | **%69,3** | %69,4 | +6,2, p < 0,001 |
| HellaSwag-TR | 1.554 | %47,4 | %58,0 | **%60,5** | %68,3 | +2,4, p = 0,005 |
| PIQA-TR | 1.838 | %62,2 | %69,5 | **%73,2** | %69,0 | +3,7, p < 0,001 |
| GSM8K-TR | 400 | %55,5 | %64,8 | **%61,5** | %68,2 | −3,2, p = 0,09 |
| Türkçe araç testi | 160 | %36,9 | %69,4 | **%67,5** | %43,8 | −1,9, p = 0,61 |
| Beceri testi, denetlenebilen kısım | 159 | 54 | 98 | **99** | 103 | 10 kazanılan, 9 kaybedilen, p = 1,0 |

Kıvılcım, aynı temel modelin başka bir ince ayarı olan [merterbak/Kivilcim-Bilge-9B-Instruct-TR](https://huggingface.co/merterbak/Kivilcim-Bilge-9B-Instruct-TR) modelidir, sürüm `18219d3c`.

- **ARC, HellaSwag, PIQA, GSM8K:** BİLGEM'in Türkçe sürümleri. Sayılarımız kendi düzeneğimizden geliyor; başka biçimde ölçülmüş sayılarla karşılaştırılamaz.
- **Türkçe araç testi:** bu proje için yazılmış 160 soru; bağımsız bir puanlayıcıyla birlikte [turkish-tool-calling-test](https://huggingface.co/datasets/abdullahdogan/turkish-tool-calling-test) veri seti olarak yayımlandı. Eksiksiz istekleri, iki çağrıyı, araç gerektirmeyen istekleri, araç sonucundan sonraki cevabı ve bir değeri eksik olan istekleri ölçer; sonuncularda doğru cevap sormaktır.
- **Beceri testi:** v0.2 henüz yokken sabitlenmiş 329 Türkçe soru. 159'u bir programla denetlenebiliyor; sayı, bütün denetimleri geçen soruların sayısıdır.

**Testler artık el değmemiş değil.** Tercih verisi bu testlerdeki hatalara bakıldıktan sonra kuruldu. Hiçbir test sorusu eğitime girmedi, ama v0.3 bu testlerde bağımsız bir ölçüm sayılmaz.

## Kullanım amacı

- Yazma, açıklama ve soru cevaplama için Türkçe sohbet asistanı.
- Ajan sistemleri için araç çağrıları; bir çağrı yürütülmeden önce bir kişi ya da program onaylamalıdır.

## Zayıf yönler

- **Kullanıcının vermediği bir değeri çoğu zaman sormak yerine uyduruyor.** Araç testinde böyle 50 isteğin yalnızca 14'ünde soruyor. Ödeme ya da rezervasyon gibi bir çağrıyı onaysız asla yürütmeyin.
- Çok adımlı hesaplarda sık hata yapar (GSM8K-TR %61,5).
- Bazı uzun cevaplar uzunluk sınırına kadar kendini tekrar eder: GSM8K'nin 400 cevabından 20'si, beceri testinin 329 cevabından 9'u.
- HellaSwag'de soruların %51'inde A şıkkını seçiyor; A bundan daha seyrek doğru.
- Yanlış, önyargılı ya da güvensiz metin üretebilir. Hukuki, tıbbi, mali, işe alım ya da eğitimle ilgili kararlarda tek dayanak olarak kullanmayın. Siyasi ve tarihî ifadeleri kesin bilgi saymayın.

## Kullanım

Sohbet biçimi: ChatML (`<|im_start|>` … `<|im_end|>`); sohbet şablonu tokenizer ile birlikte gelir. Tekrar cezasını 1,0 tutun: testlerimizde daha yüksek değerler modelin Türkçesini bozdu.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "abdullahdogan/Sezgi-Bilge-9B-Instruct-TR"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.bfloat16, device_map="auto")

messages = [{"role": "user", "content": "Kısa bir kış şiiri yazar mısın?"}]
ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
out = model.generate(ids, max_new_tokens=512, do_sample=False, repetition_penalty=1.0)
print(tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True))
```

**Araçlar.** Araçları `tools=[...]` ile (JSON şeması) verin. Model şöyle cevap verir:

```text
<tool_call>
{"name": "kargo_takip", "arguments": {"takip_no": "123456789"}}
</tool_call>
```

Sonucu `tool` rolündeki bir mesajdan okur.

**GGUF.** Q8_0 ve Q4_K_M dosyaları [abdullahdogan/Sezgi-Bilge-9B-Instruct-TR-GGUF](https://huggingface.co/abdullahdogan/Sezgi-Bilge-9B-Instruct-TR-GGUF) deposunda. Bilge tokenizer'ını tanıyan, 2026-12-12 veya sonrasına ait bir llama.cpp sürümü gerekir; v1.1.1 sürümü tanımaz.

## Eğitim

**1. aşama, talimat eğitimi (v0.2).** Nicemlenmemiş bf16 temel model üzerinde LoRA r=64; `<tool_call>` ve `</tool_call>` belirteçlerinin gömme ve çıkış satırları da eğitildi. 121.600 konuşma (72,4 milyon belirteç) üzerinde bir tur, 3.800 adım, bir A100 80 GB, 8,6 saat.

| Kaynak | Konuşma | Lisans |
|---|---|---|
| [MarulAI/Marul-SFT-TR](https://huggingface.co/datasets/MarulAI/Marul-SFT-TR), Ahmet Karakuş (Marul AI) | 90.904 | Apache-2.0 + NOTICE |
| [openeurollm/EuroMultiSynth-Instruct](https://huggingface.co/datasets/openeurollm/EuroMultiSynth-Instruct) (Türkçe) | 18.938 | Apache-2.0 |
| [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) eğitim kısmının bizim çevirimiz; Gemma 4 26B ile çevrildi, asıl metinle karşılaştırılarak denetlendi | 6.803 | MIT |
| [CohereLabs/aya_dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset) (Türkçe) | 3.682 | Apache-2.0 |
| [atasoglu/turkish-tool-calling-10k](https://huggingface.co/datasets/atasoglu/turkish-tool-calling-10k), yalnızca çağrıları denetlenebilen satırlar | 1.049 | MIT |
| Kimlik konuşmaları (ad, geliştirici, temel model) | 224 | kendimiz |

EuroMultiSynth satırlarının 4.133'ü matematik, 2.925'inde ise soruya denetlenebilir bir kural eklendi. Kapalı modellerin (GPT, Claude, Gemini) ya da Llama'nın veya Gemma 1–3'ün yazdığı hiçbir veri kullanılmadı; bütün kaynaklar [DATA_LICENSES.md](https://github.com/AbdullahProgrammerX/bilge-9b-instruct-tr/blob/main/docs/DATA_LICENSES.md) içinde listeli.

**2. aşama, tercih eğitimi (v0.3).** DPO; beta 0,1, öğrenme oranı 1e-5, ağırlığı 0,1 olan bir SFT terimi, aynı adaptörü sürdüren LoRA, bir A100. Sorular, cevapları bir programla denetlenebilen 5.000 soruluk bir havuzdan geliyor; 491'i kayıt seçimi için ayrıldı.

1. 2.807 çift, 176 adım, referans v0.2. Reddedilen cevaplar v0.2'nin kendi yanlış cevapları ve önceki bir denemenin araç çağrısı ile matematikteki yanlış cevapları.
2. 394 araç çifti, 25 adım; başlangıç ve referans 176. adımın kaydı. Yarısı istek eksiksizken çağırmaya, yarısı bir değer eksikken ya da uygun araç yokken çağırmaktan uzaklaşmaya yöneltiyor.

Eğitimden önce sabitlenen yayın kuralı: ayrılmış soruların hiçbir grubunda v0.2'nin ikiden fazla doğru cevap gerisine düşülmeyecek. Daha önceki iki deneme bu kuralı bozdu (biri araç çağırmayı bıraktı, biri değer uydurdu) ve yayınlanmadı.

## Dosyalar

- Birleştirilmiş bf16 ağırlıklar (bu deponun kök klasörü)
- `lora/`: LoRA adaptörü ve `tool_tokens.safetensors` (eğitilmiş `<tool_call>` satırları). Yüklemek için bu satırlar da gerekir; GitHub'daki `bilgetr/tool_tokens.py` dosyasına bakın.
- GGUF Q8_0 ve Q4_K_M: [abdullahdogan/Sezgi-Bilge-9B-Instruct-TR-GGUF](https://huggingface.co/abdullahdogan/Sezgi-Bilge-9B-Instruct-TR-GGUF)

## Lisans

Bilge Topluluk Lisansı 1.0: <https://bilge.gov.tr/license>

**Bilge ile geliştirilmiştir.** Bu model, TÜBİTAK BİLGEM tarafından geliştirilen Bilge-9B'den türetilmiştir. TÜBİTAK ya da BİLGEM ile bir bağı yoktur ve onlar tarafından onaylanmamıştır.

*Built with Bilge.*

## Atıf

```bibtex
@misc{dogan2026sezgi,
  title  = {Sezgi-Bilge-9B-Instruct-TR},
  author = {Doğan, Abdullah},
  year   = {2026},
  url    = {https://huggingface.co/abdullahdogan/Sezgi-Bilge-9B-Instruct-TR}
}
```
