# Sürüm notları

[English](../RELEASE_NOTES.md)

## v0.3 (2026-12-16)

Sezgi-Bilge-9B-Instruct-TR'nin ilk açık sürümü. v0.1 ve v0.2 iç adımlardı, yayınlanmadı.

**v0.2'ye göre ne değişti.** v0.2'nin kendi cevaplarıyla, doğru ve yanlışı bir programın ayırdığı bir tercih eğitimi (DPO) yapıldı (günlük 039).

- Çoktan seçmeli sorular istendiği gibi harfle cevaplanıyor: ARC %63,1 → %69,3, HellaSwag %58,0 → %60,5, PIQA %69,5 → %73,2 (hepsi anlamlı).
- Araç çağırma v0.2 düzeyinde kaldı: Türkçe araç testinde %67,5 (v0.2: %69,4, Kıvılcım: %43,8).
- Beceri testi aynı düzeyde: 159'da 99 (v0.2: 98).
- Matematik biraz geride: GSM8K %61,5 (v0.2: %64,8, anlamlı değil).

**Bilinen zayıflıklar.**

- Kullanıcının vermediği bir değeri çoğu zaman sormak yerine uyduruyor (böyle 50 isteğin 14'ünde soruyor). Her araç çağrısını yürütmeden önce onaylayın.
- Çok adımlı hesaplarda sık hata yapıyor; bazı uzun cevaplar uzunluk sınırına kadar kendini tekrar ediyor.
- HellaSwag ve GSM8K'de Kıvılcım'ın gerisinde.

**Dosyalar.** Araç belirteci satırlarıyla LoRA adaptörü, birleştirilmiş bf16 ağırlıklar, GGUF Q8_0 ve Q4_K_M. Tekrar cezasını 1,0 kullanın.

**Değerlendirme notu.** Tercih verisi bu testlerdeki hatalara bakıldıktan sonra kuruldu. Hiçbir test sorusu eğitime girmedi, ama testler v0.3 için artık el değmemiş sayılmaz.
