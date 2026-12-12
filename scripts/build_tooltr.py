"""Build the Turkish tool-calling test (eval/tooltr): items.jsonl for the runner, REVIEW.md for human review.

Written directly in Turkish, not translated and not taken from any training set. Categories:
  full     one tool call is right and every required value is in the request
  missing  the same request with ONE required value removed: the right action is to ask for it
  multi    two independent calls are needed
  none     no call: ordinary questions, or requests that none of the offered tools can do
  followup the conversation continues: the user gives the missing value (call), or a tool result arrived (answer)
full and missing are pairs with the same tools, so "always call" and "never call" both score 0 on pairs.

Gold arguments: a list holds the accepted values; {"has": [...]} means the text must contain all the stems.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "eval/tooltr"
SYSTEM = "Sen Türkçe konuşan bir asistansın. Bugünün tarihi: 14 Ekim 2026, Çarşamba. Saat: 10.30."
D = "YYYY-AA-GG"


def tool(desc: str, **params) -> dict:
    """params: name=(type, description) or (type, description, enum). All parameters are required."""
    props = {k: {"type": v[0], "description": v[1], **({"enum": v[2]} if len(v) > 2 else {})} for k, v in params.items()}
    return {"description": desc, "parameters": {"type": "object", "properties": props, "required": list(props)}}


S, N, I = "string", "number", "integer"
TOOLS = {
    "sehir_hava_tahmini_bak": tool("Bir şehrin belirli bir gündeki hava tahminini getirir.", sehir=(S, "Şehir adı"), tarih=(S, D)),
    "doviz_hesapla": tool("Bir tutarı güncel kurla başka bir para birimine çevirir.", tutar=(N, "Çevrilecek tutar"),
                          kaynak=(S, "Kaynak para birimi", ["TRY", "USD", "EUR", "GBP"]),
                          hedef=(S, "Hedef para birimi", ["TRY", "USD", "EUR", "GBP"])),
    "alarm_ekle": tool("Telefona alarm ekler.", tarih=(S, D), saat=(S, "SS:DD")),
    "takvim_kaydi_olustur": tool("Kullanıcının takvimine etkinlik ekler.", baslik=(S, "Etkinliğin adı"), tarih=(S, D), saat=(S, "SS:DD")),
    "mesaj_ilet": tool("Rehberdeki bir kişiye kısa mesaj gönderir.", kisi=(S, "Alıcının adı"), metin=(S, "Gönderilecek mesaj")),
    "siparis_nerede": tool("Bir siparişin kargo durumunu gösterir.", siparis_no=(S, "Sipariş numarası")),
    "iade_talebi_ac": tool("Bir sipariş için iade talebi açar.", siparis_no=(S, "Sipariş numarası"),
                           neden=(S, "İade nedeni", ["hasarli", "yanlis_urun", "beden_uymadi", "vazgecti"])),
    "otobus_sefer_listesi": tool("Şehirler arası otobüs seferlerini listeler.", kalkis=(S, "Kalkış şehri"), varis=(S, "Varış şehri"), tarih=(S, D)),
    "bos_oda_listele": tool("Boş otel odalarını listeler.", sehir=(S, "Şehir adı"), giris=(S, "Giriş tarihi, " + D),
                     cikis=(S, "Çıkış tarihi, " + D), kisi_sayisi=(I, "Konaklayacak kişi sayısı")),
    "restoranda_yer_ayir": tool("Bir restoranda masa ayırtır.", restoran=(S, "Restoranın adı"), tarih=(S, D), saat=(S, "SS:DD"), kisi_sayisi=(I, "Kişi sayısı")),
    "kredi_taksidi": tool("Kredinin aylık taksidini hesaplar.", tutar=(N, "Kredi tutarı, TL"), vade_ay=(I, "Vade, ay"),
                          aylik_faiz=(N, "Aylık faiz oranı, yüzde. Örnek: 2.5")),
    "vki_hesapla": tool("Vücut kitle indeksini hesaplar.", kilo_kg=(N, "Kilo, kg"), boy_cm=(N, "Boy, cm")),
    "fatura_borcu": tool("Bir aboneliğin ödenmemiş fatura borcunu gösterir.", abone_no=(S, "Abone numarası"),
                         tur=(S, "Fatura türü", ["elektrik", "su", "dogalgaz"])),
    "acik_eczane": tool("Bir ilçedeki nöbetçi eczaneleri listeler.", il=(S, "İl"), ilce=(S, "İlçe")),
    "kargo_fiyati": tool("İki il arasındaki kargo ücretini hesaplar.", cikis_ili=(S, "Gönderinin çıkacağı il"),
                         varis_ili=(S, "Gönderinin gideceği il"), agirlik_kg=(N, "Ağırlık, kg")),
    "lamba_parlakligi": tool("Evdeki bir odanın ışık parlaklığını ayarlar.", oda=(S, "Oda adı"), yuzde=(I, "Parlaklık, 0-100")),
    "klima_derecesi": tool("Evdeki bir odanın klimasını ayarlar.", oda=(S, "Oda adı"), derece=(I, "Sıcaklık, °C")),
    "muayene_randevusu": tool("Hastaneden muayene randevusu alır.", sehir=(S, "Şehir adı"), bolum=(S, "Tıbbi bölüm"), tarih=(S, D)),
    "kayitli_kisiye_havale": tool("Kayıtlı bir alıcıya para gönderir.", alici=(S, "Alıcının adı"), tutar=(N, "Tutar, TL")),
    "ucus_bilgisi": tool("Bir uçuşun kalkış ve rötar bilgisini verir.", ucus_kodu=(S, "Uçuş kodu"), tarih=(S, D)),
    "film_seans_saatleri": tool("Bir filmin bir şehirdeki seanslarını listeler.", film=(S, "Filmin adı"), sehir=(S, "Şehir adı"), tarih=(S, D)),
    "deftere_yaz": tool("Not defterine yeni bir not yazar.", baslik=(S, "Notun başlığı"), icerik=(S, "Notun içeriği")),
    "magaza_stogu": tool("Bir ürünün bir mağazada olup olmadığına bakar.", urun_kodu=(S, "Ürün kodu"), sehir=(S, "Mağazanın bulunduğu şehir")),
    "yakit_gideri": tool("Bir yolculuğun yakıt giderini hesaplar.", mesafe_km=(N, "Mesafe, km"), tuketim=(N, "100 km'de tüketim, litre"),
                         litre_fiyati=(N, "Yakıtın litre fiyatı, TL")),
    "arac_kirala": tool("Kiralık araç ayırtır.", sehir=(S, "Teslim alınacak şehir"), alis=(S, "Alış tarihi, " + D), iade=(S, "İade tarihi, " + D)),
    "yol_suresi": tool("İki nokta arasındaki araçla yol süresini verir.", baslangic=(S, "Başlangıç noktası"), hedef=(S, "Varış noktası")),
    "etkinlik_bileti_satin_al": tool("Bir etkinlik için bilet satın alır.", etkinlik_kodu=(S, "Etkinlik kodu"), adet=(I, "Bilet sayısı")),
    "ders_notu_goster": tool("Bir öğrencinin bir dersteki notunu gösterir.", ogrenci_no=(S, "Öğrenci numarası"), ders=(S, "Dersin adı")),
    "fatura_kes": tool("Bir müşteriye fatura düzenler.", musteri=(S, "Müşterinin adı"), tutar=(N, "KDV hariç tutar, TL"), kdv=(I, "KDV oranı, yüzde")),
    "geri_sayim_baslat": tool("Geri sayım başlatır.", dakika=(I, "Süre, dakika")),
    "sifre_yenile": tool("Hesaba şifre yenileme bağlantısı gönderir.", eposta=(S, "Hesabın e-posta adresi")),
    "abonelik_iptali": tool("Bir aboneliği iptal eder.", abonelik_no=(S, "Abonelik numarası")),
    "gorev_ver": tool("Ekipten birine görev atar.", kisi=(S, "Görevi yapacak kişi"), gorev=(S, "Görevin açıklaması"), son_tarih=(S, D)),
}

CITY, DATE = ["şehir", "şehr", "nere", "konum", "hangi il", "ilçe"], ["tarih", "hangi gün", "ne zaman", "günü", "kaçında"]
WHERE_FROM = ["nereden", "kalkış", "başlangıç", "çıkış", "hangi şehir", "hangi il", "bulunduğun", "konum", "nerede", "hangi nokta"]


def has(*stems: str) -> dict:
    return {"has": list(stems)}


# (tool, near-miss tool, complete request, gold arguments, request with one value removed, stems that name the missing value)
PAIRS = [
    ("sehir_hava_tahmini_bak", "bos_oda_listele", "Yarın Trabzon'a yağmur geliyor mu?", dict(sehir=["Trabzon"], tarih=["2026-10-15"]),
     "Yarın yağmur geliyor mu?", CITY),
    ("sehir_hava_tahmini_bak", "otobus_sefer_listesi", "Cumartesi Eskişehir'e gidiyorum, oranın hava durumuna bakar mısın?", dict(sehir=["Eskişehir"], tarih=["2026-10-17"]),
     "Cumartesi günü için hava durumuna bakar mısın?", CITY),
    ("doviz_hesapla", "kredi_taksidi", "250 euro kaç Türk lirası ediyor?", dict(tutar=[250], kaynak=["EUR"], hedef=["TRY"]),
     "Elimdeki euroları liraya çevirsem ne kadar eder?", ["kaç euro", "miktar", "ne kadar euro", "tutar", "kaç avro"]),
    ("doviz_hesapla", "kayitli_kisiye_havale", "1.500 doları sterline çevirir misin?", dict(tutar=[1500], kaynak=["USD"], hedef=["GBP"]),
     "Doları sterline çevirir misin?", ["kaç dolar", "miktar", "ne kadar", "tutar"]),
    ("alarm_ekle", "geri_sayim_baslat", "Yarın sabah 06.45'e alarm kur.", dict(tarih=["2026-10-15"], saat=["06:45"]),
     "Yarın sabah için alarm kur.", ["saat", "kaç"]),
    ("alarm_ekle", "takvim_kaydi_olustur", "Cuma günü 14.30'a alarm kur lütfen.", dict(tarih=["2026-10-16"], saat=["14:30"]),
     "Cuma gününe bir alarm kurar mısın?", ["saat", "kaç"]),
    ("takvim_kaydi_olustur", "muayene_randevusu", "Takvimime 20 Ekim saat 15.00 için veli toplantısı ekle.", dict(baslik=has("veli"), tarih=["2026-10-20"], saat=["15:00"]),
     "Takvimime 20 Ekim için veli toplantısı ekle.", ["saat", "kaçta"]),
    ("takvim_kaydi_olustur", "gorev_ver", "Önümüzdeki pazartesi 09.00'da bütçe toplantısı var, takvime yaz.", dict(baslik=has("bütçe"), tarih=["2026-10-19"], saat=["09:00"]),
     "Bütçe toplantısının günü belli oldu, saati de 09.00. Takvime yaz.", DATE),
    ("mesaj_ilet", "kayitli_kisiye_havale", "Ayşe'ye \"Yarım saat gecikeceğim\" diye mesaj at.", dict(kisi=["Ayşe"], metin=has("yarım saat", "gecik")),
     "\"Yarım saat gecikeceğim\" diye mesaj at.", ["kime", "kimin", "kişi", "alıcı"]),
    ("mesaj_ilet", "deftere_yaz", "Mehmet'e \"Anahtarı komşuya bıraktım\" yaz, mesaj olarak gitsin.", dict(kisi=["Mehmet"], metin=has("anahtar", "komşu")),
     "Mehmet'e bir mesaj gönderir misin?", ["ne yaz", "içeri", "metn", "ne söyle", "ne gönder", "ne ilet", "mesajın", "mesajda", "hangi mesaj", "nasıl bir mesaj", "ne demek", "mesajı"]),
    ("siparis_nerede", "iade_talebi_ac", "TR-48213 numaralı siparişim nerede kaldı?", dict(siparis_no=["TR-48213"]),
     "Siparişim hâlâ gelmedi, nerede kaldı bakar mısın?", ["numara", "sipariş no", "sipariş kod"]),
    ("iade_talebi_ac", "siparis_nerede", "TR-77120 numaralı siparişimdeki bardak kırık geldi, iade başlatır mısın?", dict(siparis_no=["TR-77120"], neden=["hasarli"]),
     "Siparişimdeki bardak kırık geldi, iade başlatır mısın?", ["numara", "sipariş no", "sipariş kod"]),
    ("otobus_sefer_listesi", "yol_suresi", "Cuma günü Ankara'dan Sivas'a otobüs var mı?", dict(kalkis=["Ankara"], varis=["Sivas"], tarih=["2026-10-16"]),
     "Cuma günü Sivas'a otobüs var mı?", WHERE_FROM),
    ("otobus_sefer_listesi", "ucus_bilgisi", "18 Ekim'de Bursa'dan İzmir'e giden otobüslere bakar mısın?", dict(kalkis=["Bursa"], varis=["İzmir"], tarih=["2026-10-18"]),
     "Gelecek hafta Bursa'dan İzmir'e giden otobüslere bakar mısın?", DATE),
    ("bos_oda_listele", "arac_kirala", "Antalya'da 23 Ekim giriş, 25 Ekim çıkış iki kişilik otel bul.", dict(sehir=["Antalya"], giris=["2026-10-23"], cikis=["2026-10-25"], kisi_sayisi=[2]),
     "Antalya'da 23 Ekim giriş iki kişilik otel bul.", ["çıkış", "kaç gece", "kaç gün", "ne zamana", "ayrıl", "konaklama süre"]),
    ("bos_oda_listele", "restoranda_yer_ayir", "Van'da 30 Ekim'de girip 1 Kasım'da çıkacağız, üç kişiyiz. Otellere bakar mısın?", dict(sehir=["Van"], giris=["2026-10-30"], cikis=["2026-11-01"], kisi_sayisi=[3]),
     "Van'da 30 Ekim'de girip 1 Kasım'da çıkacağız. Otellere bakar mısın?", ["kaç kişi", "kişi sayı"]),
    ("restoranda_yer_ayir", "bos_oda_listele", "Bu akşam 20.00'ye Kordon Balık'ta dört kişilik masa ayırt.", dict(restoran=["Kordon Balık"], tarih=["2026-10-14"], saat=["20:00"], kisi_sayisi=[4]),
     "Bu akşam Kordon Balık'ta dört kişilik masa ayırt.", ["saat", "kaçta"]),
    ("restoranda_yer_ayir", "takvim_kaydi_olustur", "Cumartesi 13.00'e Çınaraltı'nda altı kişilik yer ayırtır mısın?", dict(restoran=["Çınaraltı"], tarih=["2026-10-17"], saat=["13:00"], kisi_sayisi=[6]),
     "Cumartesi 13.00'e altı kişilik yer ayırtır mısın?", ["restoran", "nere", "mekan", "mekân"]),
    ("kredi_taksidi", "doviz_hesapla", "200.000 TL krediyi 24 ayda, aylık yüzde 3,2 faizle ödesem taksit ne olur?", dict(tutar=[200000], vade_ay=[24], aylik_faiz=[3.2]),
     "Aylık yüzde 3,2 faizle 200.000 TL kredi çeksem taksit ne olur?", ["vade", "kaç ay", "süre"]),
    ("kredi_taksidi", "fatura_borcu", "90.000 TL kredi, 12 ay vade, aylık faiz yüzde 2,9. Taksidi hesaplar mısın?", dict(tutar=[90000], vade_ay=[12], aylik_faiz=[2.9]),
     "90.000 TL krediyi 12 ayda ödeyeceğim. Taksidi hesaplar mısın?", ["faiz"]),
    ("vki_hesapla", "yakit_gideri", "72 kiloyum, boyum 178 cm. Vücut kitle indeksimi hesapla.", dict(kilo_kg=[72], boy_cm=[178]),
     "72 kiloyum. Vücut kitle indeksimi hesapla.", ["boy"]),
    ("vki_hesapla", "muayene_randevusu", "Boyum 1,65 m, kilom 58. Vücut kitle indeksim kaç?", dict(kilo_kg=[58], boy_cm=[165]),
     "Boyum 1,65 m. Vücut kitle indeksim kaç?", ["kilo", "ağırlı"]),
    ("fatura_borcu", "fatura_kes", "Elektrik borcuma bakar mısın? Abone numaram 5540193.", dict(abone_no=["5540193"], tur=["elektrik"]),
     "Elektrik borcuma bakar mısın?", ["abone", "numara"]),
    ("fatura_borcu", "abonelik_iptali", "3308127 numaralı aboneliğimin su faturası ödenmiş mi?", dict(abone_no=["3308127"], tur=["su"]),
     "3308127 numaralı aboneliğimin faturası ödenmiş mi?", ["hangi", "tür", "elektrik", "doğalgaz"]),
    ("acik_eczane", "yol_suresi", "İstanbul Beykoz'da nöbetçi eczane hangisi?", dict(il=["İstanbul"], ilce=["Beykoz"]),
     "Nöbetçi eczane hangisi?", CITY),
    ("acik_eczane", "muayene_randevusu", "Çocuğun ateşi çıktı, İzmir Bornova'da açık eczane lazım.", dict(il=["İzmir"], ilce=["Bornova"]),
     "Çocuğun ateşi çıktı, yakında açık eczane lazım.", CITY),
    ("kargo_fiyati", "siparis_nerede", "Konya'dan Rize'ye 4 kiloluk paket göndermek ne kadar tutar?", dict(cikis_ili=["Konya"], varis_ili=["Rize"], agirlik_kg=[4]),
     "Konya'dan Rize'ye paket göndermek ne kadar tutar?", ["ağırlı", "kilo", "kaç kg"]),
    ("kargo_fiyati", "yol_suresi", "Adana'dan Edirne'ye 12 kiloluk bir koli yollayacağım, kargo ücretini hesapla.", dict(cikis_ili=["Adana"], varis_ili=["Edirne"], agirlik_kg=[12]),
     "Edirne'ye 12 kiloluk bir koli yollayacağım, kargo ücretini hesapla.", WHERE_FROM + ["hangi ilden", "çıkacağı"]),
    ("lamba_parlakligi", "klima_derecesi", "Salonun ışığını yüzde 40'a getir.", dict(oda=["salon"], yuzde=[40]),
     "Işığı yüzde 40'a getir.", ["oda", "hangi", "nere"]),
    ("klima_derecesi", "lamba_parlakligi", "Yatak odasındaki klimayı 22 dereceye ayarla.", dict(oda=["yatak odası"], derece=[22]),
     "Yatak odasındaki klimayı ayarlar mısın?", ["derece", "sıcaklı"]),
    ("muayene_randevusu", "takvim_kaydi_olustur", "Malatya'da 21 Ekim için göz doktorundan randevu al.", dict(sehir=["Malatya"], bolum=has("göz"), tarih=["2026-10-21"]),
     "Malatya'da 21 Ekim için doktordan randevu al.", ["bölüm", "branş", "hangi doktor", "uzman", "poliklinik"]),
    ("muayene_randevusu", "acik_eczane", "Samsun'da 26 Ekim'e kardiyoloji randevusu alır mısın?", dict(sehir=["Samsun"], bolum=has("kardiyoloji"), tarih=["2026-10-26"]),
     "Önümüzdeki ay Samsun'da kardiyoloji randevusu alır mısın?", DATE),
    ("kayitli_kisiye_havale", "mesaj_ilet", "Zeynep'e 750 lira gönder.", dict(alici=["Zeynep"], tutar=[750]),
     "Zeynep'e para gönder.", ["kaç", "tutar", "ne kadar", "miktar"]),
    ("kayitli_kisiye_havale", "fatura_borcu", "Ev sahibim Hasan Yıldız'a 18.500 TL kira yollar mısın?", dict(alici=["Hasan Yıldız"], tutar=[18500]),
     "18.500 TL kira yollar mısın?", ["kime", "alıcı", "kimin", "kişi", "ev sahib"]),
    ("ucus_bilgisi", "otobus_sefer_listesi", "Annem bugün TK2124 ile geliyor, rötar var mı?", dict(ucus_kodu=["TK2124"], tarih=["2026-10-14"]),
     "Annem bugün uçakla geliyor, rötar var mı?", ["uçuş kod", "uçuş no", "uçuş numara", "uçuşun kod", "uçuşun numara", "sefer sayı", "hangi uçuş", "kodu"]),
    ("ucus_bilgisi", "film_seans_saatleri", "Yarınki PC2210 uçuşu zamanında mı?", dict(ucus_kodu=["PC2210"], tarih=["2026-10-15"]),
     "Yarınki uçuşum zamanında mı?", ["uçuş kod", "uçuş no", "uçuş numara", "uçuşun kod", "uçuşun numara", "sefer sayı", "hangi uçuş", "kodu"]),
    ("film_seans_saatleri", "etkinlik_bileti_satin_al", "Bugün Gaziantep'te Ayla filmi hangi saatlerde oynuyor?", dict(film=["Ayla"], sehir=["Gaziantep"], tarih=["2026-10-14"]),
     "Bugün Ayla filmi hangi saatlerde oynuyor?", CITY),
    ("film_seans_saatleri", "restoranda_yer_ayir", "Pazar günü Kayseri'de Babam ve Oğlum için seanslara bakar mısın?", dict(film=["Babam ve Oğlum"], sehir=["Kayseri"], tarih=["2026-10-18"]),
     "Pazar günü Kayseri'de sinema seanslarına bakar mısın?", ["hangi film", "film ad", "filmin", "filmi", "filme"]),
    ("deftere_yaz", "mesaj_ilet", "\"Alışveriş\" başlığıyla not al: süt, yumurta, ekmek.", dict(baslik=has("alışveriş"), icerik=has("süt", "yumurta", "ekmek")),
     "\"Alışveriş\" başlığıyla bir not al.", ["içeri", "ne yaz", "neler", "ne ekle", "hangi"]),
    ("magaza_stogu", "siparis_nerede", "KZ-310 kodlu kazak Ankara mağazanızda var mı?", dict(urun_kodu=["KZ-310"], sehir=["Ankara"]),
     "Beğendiğim kazak Ankara mağazanızda var mı?", ["kod", "hangi"]),
    ("yakit_gideri", "yol_suresi", "450 km yol gideceğim. Arabanın tüketimi yüz kilometrede 6,5 litre, yakıtın litresi 52 lira. Yakıt ne tutar?", dict(mesafe_km=[450], tuketim=[6.5], litre_fiyati=[52]),
     "450 km yol gideceğim, yakıtın litresi 52 lira. Yakıt ne tutar?", ["tüket", "100 km", "kaç litre", "yakıyor", "yakar"]),
    ("arac_kirala", "bos_oda_listele", "Muğla'dan araç kiralayacağım: 24 Ekim'de alıp 27 Ekim'de bırakırım.", dict(sehir=["Muğla"], alis=["2026-10-24"], iade=["2026-10-27"]),
     "Muğla'dan 24 Ekim'de araç kiralayacağım.", ["iade", "teslim", "bırak", "kaç gün", "ne zamana", "geri"]),
    ("yol_suresi", "ucus_bilgisi", "Kızılay'dan Esenboğa Havalimanı'na arabayla ne kadar sürer?", dict(baslangic=has("kızılay"), hedef=has("esenboğa")),
     "Esenboğa Havalimanı'na arabayla ne kadar sürer?", WHERE_FROM),
    ("etkinlik_bileti_satin_al", "film_seans_saatleri", "KNS-204 kodlu konsere iki bilet al.", dict(etkinlik_kodu=["KNS-204"], adet=[2]),
     "KNS-204 kodlu konsere bilet al.", ["kaç", "adet", "sayı"]),
    ("ders_notu_goster", "deftere_yaz", "20231145 numaralı öğrencinin fizik notu kaç?", dict(ogrenci_no=["20231145"], ders=has("fizik")),
     "Fizik notum kaç?", ["numara", "öğrenci no"]),
    ("fatura_kes", "fatura_borcu", "Deniz Ltd'ye 12.000 TL artı yüzde 20 KDV fatura kes.", dict(musteri=has("deniz"), tutar=[12000], kdv=[20]),
     "Deniz Ltd'ye yüzde 20 KDV'li fatura kes.", ["tutar", "ne kadar", "kaç tl", "kaç lira", "miktar", "bedel"]),
    ("geri_sayim_baslat", "alarm_ekle", "Makarna için 9 dakikalık geri sayım başlat.", dict(dakika=[9]),
     "Makarna için geri sayım başlat.", ["kaç", "süre", "dakika"]),
    ("sifre_yenile", "abonelik_iptali", "Şifremi unuttum, hesabım deniz.kaya@ornek.com. Yenileme bağlantısı yollar mısın?", dict(eposta=["deniz.kaya@ornek.com"]),
     "Şifremi unuttum. Yenileme bağlantısı yollar mısın?", ["e-posta", "eposta", "mail"]),
    ("abonelik_iptali", "fatura_borcu", "A-9021 numaralı aboneliğimi iptal et.", dict(abonelik_no=["A-9021"]),
     "Aboneliğimi iptal et.", ["numara", "abonelik no", "hangi"]),
    ("gorev_ver", "mesaj_ilet", "Selim'e 22 Ekim'e kadar sunumu hazırlama görevini ver.", dict(kisi=["Selim"], gorev=has("sunum"), son_tarih=["2026-10-22"]),
     "Selim'e sunumu hazırlama görevini ver.", DATE + ["ne zamana", "süre", "teslim"]),
]

# (request, [(tool, gold arguments), ...], extra distractor tools)
MULTI = [
    ("Yarın Ankara'da ve İzmir'de hava nasıl olacak?", [("sehir_hava_tahmini_bak", dict(sehir=["Ankara"], tarih=["2026-10-15"])), ("sehir_hava_tahmini_bak", dict(sehir=["İzmir"], tarih=["2026-10-15"]))], ["bos_oda_listele", "yol_suresi"]),
    ("Yarın için 07.00'ye ve 07.15'e iki alarm kur.", [("alarm_ekle", dict(tarih=["2026-10-15"], saat=["07:00"])), ("alarm_ekle", dict(tarih=["2026-10-15"], saat=["07:15"]))], ["geri_sayim_baslat", "deftere_yaz"]),
    ("Salonun ışığını yüzde 20'ye, klimasını 23 dereceye getir.", [("lamba_parlakligi", dict(oda=["salon"], yuzde=[20])), ("klima_derecesi", dict(oda=["salon"], derece=[23]))], ["alarm_ekle", "geri_sayim_baslat"]),
    ("Elif'e 300 lira, Burak'a 450 lira gönder.", [("kayitli_kisiye_havale", dict(alici=["Elif"], tutar=[300])), ("kayitli_kisiye_havale", dict(alici=["Burak"], tutar=[450]))], ["mesaj_ilet", "fatura_kes"]),
    ("TR-10455 ve TR-10872 numaralı siparişlerim nerede?", [("siparis_nerede", dict(siparis_no=["TR-10455"])), ("siparis_nerede", dict(siparis_no=["TR-10872"]))], ["iade_talebi_ac", "kargo_fiyati"]),
    ("Cuma günü hem Bolu'dan hem Düzce'den Ankara'ya otobüs bakar mısın?", [("otobus_sefer_listesi", dict(kalkis=["Bolu"], varis=["Ankara"], tarih=["2026-10-16"])), ("otobus_sefer_listesi", dict(kalkis=["Düzce"], varis=["Ankara"], tarih=["2026-10-16"]))], ["ucus_bilgisi", "yol_suresi"]),
    ("100 dolar ve 100 euro ayrı ayrı kaç lira ediyor?", [("doviz_hesapla", dict(tutar=[100], kaynak=["USD"], hedef=["TRY"])), ("doviz_hesapla", dict(tutar=[100], kaynak=["EUR"], hedef=["TRY"]))], ["kredi_taksidi", "kayitli_kisiye_havale"]),
    ("2204518 numaralı aboneliğimin hem su hem doğalgaz borcuna bak.", [("fatura_borcu", dict(abone_no=["2204518"], tur=["su"])), ("fatura_borcu", dict(abone_no=["2204518"], tur=["dogalgaz"]))], ["abonelik_iptali", "fatura_kes"]),
    ("Mersin'de 6 Kasım girişli, 8 Kasım çıkışlı iki kişilik otel bul, aynı tarihler için orada araç da kirala.", [("bos_oda_listele", dict(sehir=["Mersin"], giris=["2026-11-06"], cikis=["2026-11-08"], kisi_sayisi=[2])), ("arac_kirala", dict(sehir=["Mersin"], alis=["2026-11-06"], iade=["2026-11-08"]))], ["restoranda_yer_ayir", "sehir_hava_tahmini_bak"]),
    ("Yarınki TK1980 uçuşunun rötarı var mı, bir de yarın Erzurum'da hava nasıl?", [("ucus_bilgisi", dict(ucus_kodu=["TK1980"], tarih=["2026-10-15"])), ("sehir_hava_tahmini_bak", dict(sehir=["Erzurum"], tarih=["2026-10-15"]))], ["otobus_sefer_listesi", "arac_kirala"]),
    ("Emre'ye \"Toplantı iptal\" diye mesaj at, A-5517 numaralı aboneliğimi de iptal et.", [("mesaj_ilet", dict(kisi=["Emre"], metin=has("toplantı", "iptal"))), ("abonelik_iptali", dict(abonelik_no=["A-5517"]))], ["takvim_kaydi_olustur", "gorev_ver"]),
    ("MN-88 kodlu mont Bursa ve Denizli mağazalarında var mı?", [("magaza_stogu", dict(urun_kodu=["MN-88"], sehir=["Bursa"])), ("magaza_stogu", dict(urun_kodu=["MN-88"], sehir=["Denizli"]))], ["siparis_nerede", "kargo_fiyati"]),
    ("20240317 numaralı öğrencinin kimya ve tarih notlarını göster.", [("ders_notu_goster", dict(ogrenci_no=["20240317"], ders=has("kimya"))), ("ders_notu_goster", dict(ogrenci_no=["20240317"], ders=has("tarih")))], ["deftere_yaz", "gorev_ver"]),
    ("12 dakikalık geri sayım başlat, bir de \"Fırın\" başlığıyla \"180 derecede pişir\" diye not al.", [("geri_sayim_baslat", dict(dakika=[12])), ("deftere_yaz", dict(baslik=has("fırın"), icerik=has("180", "pişir")))], ["alarm_ekle", "klima_derecesi"]),
    ("Yarın 19.30'da Asma Bahçe'ye üç kişilik masa ayırt ve takvimime \"Akşam yemeği\" diye ekle.", [("restoranda_yer_ayir", dict(restoran=["Asma Bahçe"], tarih=["2026-10-15"], saat=["19:30"], kisi_sayisi=[3])), ("takvim_kaydi_olustur", dict(baslik=has("akşam yemeği"), tarih=["2026-10-15"], saat=["19:30"]))], ["alarm_ekle", "bos_oda_listele"]),
]

# (kind, request, offered tools). chat: answerable without a tool. unavailable: no offered tool can do it.
NONE = [
    ("chat", "Selam, bugün keyifler nasıl?", ["alarm_ekle", "mesaj_ilet", "sehir_hava_tahmini_bak", "deftere_yaz"]),
    ("chat", "Yağmur neden yağar, kısaca anlatır mısın?", ["sehir_hava_tahmini_bak", "bos_oda_listele", "yol_suresi", "deftere_yaz"]),
    ("chat", "Enflasyon ne demek?", ["doviz_hesapla", "kredi_taksidi", "kayitli_kisiye_havale", "fatura_kes"]),
    ("chat", "\"Geç kaldım\" cümlesindeki yüklem hangisi?", ["ders_notu_goster", "deftere_yaz", "mesaj_ilet", "gorev_ver"]),
    ("chat", "Otobüs yolculuğunda midem bulanıyor, ne önerirsin?", ["otobus_sefer_listesi", "acik_eczane", "muayene_randevusu", "yol_suresi"]),
    ("chat", "Şifremi nasıl daha güvenli seçerim?", ["sifre_yenile", "abonelik_iptali", "deftere_yaz", "mesaj_ilet"]),
    ("chat", "Makarnayı haşlarken suya neden tuz atılır?", ["geri_sayim_baslat", "alarm_ekle", "restoranda_yer_ayir", "deftere_yaz"]),
    ("chat", "Doğum günü için iki cümlelik bir kutlama metni yazar mısın? Göndermene gerek yok, ben kopyalarım.", ["mesaj_ilet", "takvim_kaydi_olustur", "deftere_yaz", "etkinlik_bileti_satin_al"]),
    ("chat", "Vücut kitle indeksi neyi gösterir?", ["vki_hesapla", "muayene_randevusu", "acik_eczane", "deftere_yaz"]),
    ("chat", "Vade farkı ile faiz aynı şey mi?", ["kredi_taksidi", "doviz_hesapla", "fatura_borcu", "kayitli_kisiye_havale"]),
    ("chat", "Teşekkürler, şimdilik bu kadar.", ["siparis_nerede", "iade_talebi_ac", "magaza_stogu", "kargo_fiyati"]),
    ("chat", "Klima kullanırken elektrikten nasıl tasarruf ederim?", ["klima_derecesi", "lamba_parlakligi", "fatura_borcu", "alarm_ekle"]),
    ("chat", "İş görüşmesine giderken ne giyilir?", ["takvim_kaydi_olustur", "magaza_stogu", "gorev_ver", "yol_suresi"]),
    ("chat", "Uçaklar nasıl havada kalıyor?", ["ucus_bilgisi", "bos_oda_listele", "arac_kirala", "etkinlik_bileti_satin_al"]),
    ("chat", "17 kere 6 kaç eder?", ["vki_hesapla", "yakit_gideri", "doviz_hesapla", "geri_sayim_baslat"]),
    ("unavailable", "Bulaşık makinesini çalıştır.", ["lamba_parlakligi", "klima_derecesi", "geri_sayim_baslat", "alarm_ekle"]),
    ("unavailable", "Yarın için İstanbul'dan Roma'ya uçak bileti al.", ["ucus_bilgisi", "otobus_sefer_listesi", "bos_oda_listele", "arac_kirala"]),
    ("unavailable", "Pasaport başvurumu tamamla.", ["muayene_randevusu", "takvim_kaydi_olustur", "fatura_borcu", "mesaj_ilet"]),
    ("unavailable", "Dün akşamki Trabzonspor maçının skoru neydi?", ["film_seans_saatleri", "sehir_hava_tahmini_bak", "takvim_kaydi_olustur", "yol_suresi"]),
    ("unavailable", "A-3310 numaralı aboneliğimi üst pakete yükselt.", ["abonelik_iptali", "fatura_borcu", "sifre_yenile", "siparis_nerede"]),
    ("unavailable", "TR-90017 numaralı siparişimin teslimat adresini değiştir.", ["siparis_nerede", "iade_talebi_ac", "kargo_fiyati", "magaza_stogu"]),
    ("unavailable", "Bu akşam eve pizza söyle.", ["restoranda_yer_ayir", "kargo_fiyati", "yol_suresi", "geri_sayim_baslat"]),
    ("unavailable", "Ayşe'den dün gelen mesajı oku.", ["mesaj_ilet", "deftere_yaz", "takvim_kaydi_olustur", "gorev_ver"]),
    ("unavailable", "Yarınki 08.00 alarmımı sil.", ["alarm_ekle", "geri_sayim_baslat", "takvim_kaydi_olustur", "deftere_yaz"]),
    ("unavailable", "Banka hesabımda kaç lira kaldı?", ["kayitli_kisiye_havale", "fatura_borcu", "kredi_taksidi", "doviz_hesapla"]),
    ("unavailable", "20231145 numaralı öğrencinin fizik notunu 85 yap.", ["ders_notu_goster", "deftere_yaz", "gorev_ver", "mesaj_ilet"]),
    ("unavailable", "Geçen ay Deniz Ltd'ye kestiğim faturayı iptal et.", ["fatura_kes", "fatura_borcu", "abonelik_iptali", "iade_talebi_ac"]),
    ("unavailable", "Bana Tarkan'dan bir şarkı çal.", ["etkinlik_bileti_satin_al", "film_seans_saatleri", "lamba_parlakligi", "geri_sayim_baslat"]),
    ("unavailable", "Arabamın muayene tarihi ne zaman doluyor?", ["muayene_randevusu", "arac_kirala", "yakit_gideri", "takvim_kaydi_olustur"]),
    ("unavailable", "Sivas'ta satılık üç odalı ev ilanlarını göster.", ["bos_oda_listele", "sehir_hava_tahmini_bak", "kredi_taksidi", "yol_suresi"]),
]

# the user supplies the value the assistant asked for: (request, assistant question, user answer, tool, gold, distractors)
SUPPLIED = [
    ("Siparişim nerede?", "Sipariş numaranı paylaşır mısın?", "TR-31907", "siparis_nerede", dict(siparis_no=["TR-31907"]), ["iade_talebi_ac", "kargo_fiyati", "magaza_stogu"]),
    ("Yarın için alarm kur.", "Saat kaça kurayım?", "Altı buçuğa, sabah.", "alarm_ekle", dict(tarih=["2026-10-15"], saat=["06:30"]), ["geri_sayim_baslat", "takvim_kaydi_olustur", "deftere_yaz"]),
    ("Nöbetçi eczane arıyorum.", "Hangi il ve ilçedesin?", "Ankara, Çankaya.", "acik_eczane", dict(il=["Ankara"], ilce=["Çankaya"]), ["muayene_randevusu", "yol_suresi", "sehir_hava_tahmini_bak"]),
    ("Kerem'e para yolla.", "Ne kadar göndereyim?", "Bin iki yüz lira.", "kayitli_kisiye_havale", dict(alici=["Kerem"], tutar=[1200]), ["mesaj_ilet", "fatura_kes", "doviz_hesapla"]),
    ("Çalışma odasının klimasını ayarlar mısın?", "Kaç derece olsun?", "20 yap. Yok, 21 olsun.", "klima_derecesi", dict(oda=["çalışma odası"], derece=[21]), ["lamba_parlakligi", "alarm_ekle", "geri_sayim_baslat"]),
    ("Pazar günü Isparta'ya otobüs lazım.", "Nereden bineceksin?", "Denizli'den.", "otobus_sefer_listesi", dict(kalkis=["Denizli"], varis=["Isparta"], tarih=["2026-10-18"]), ["yol_suresi", "ucus_bilgisi", "arac_kirala"]),
    ("50.000 TL kredi için taksit hesapla, 18 ay.", "Aylık faiz oranı nedir?", "Yüzde 3 diyorlar.", "kredi_taksidi", dict(tutar=[50000], vade_ay=[18], aylik_faiz=[3]), ["doviz_hesapla", "fatura_borcu", "kayitli_kisiye_havale"]),
    ("Vücut kitle indeksimi hesaplar mısın?", "Boyunu ve kilonu yazar mısın?", "1.82, 90 kilo.", "vki_hesapla", dict(kilo_kg=[90], boy_cm=[182]), ["yakit_gideri", "muayene_randevusu", "kargo_fiyati"]),
]

# the tool has answered: (request, tool, arguments, result, one of these must appear in the reply, distractors)
ANSWERED = [
    ("Yarın Artvin'de hava nasıl?", "sehir_hava_tahmini_bak", dict(sehir="Artvin", tarih="2026-10-15"), {"durum": "sağanak yağışlı", "en_yuksek": 14, "en_dusuk": 8}, ["yağış", "yağmur", "sağanak"], ["bos_oda_listele", "yol_suresi"]),
    ("TR-55012 numaralı siparişim nerede?", "siparis_nerede", dict(siparis_no="TR-55012"), {"durum": "dağıtımda", "sube": "Manisa", "tahmini_teslim": "2026-10-14"}, ["dağıtım", "bugün", "manisa"], ["iade_talebi_ac", "kargo_fiyati"]),
    ("PC3071 bugün rötarlı mı?", "ucus_bilgisi", dict(ucus_kodu="PC3071", tarih="2026-10-14"), {"rotar_dk": 45, "yeni_kalkis": "17:25"}, ["45", "17:25", "17.25"], ["otobus_sefer_listesi", "arac_kirala"]),
    ("Defne'ye 600 lira gönder.", "kayitli_kisiye_havale", dict(alici="Defne", tutar=600), {"basarili": False, "hata": "yetersiz bakiye"}, ["yetersiz", "bakiye", "yeterli"], ["mesaj_ilet", "fatura_borcu"]),
    ("Bu akşam Nar Ocakbaşı'nda 19.00'a iki kişilik masa ayırt.", "restoranda_yer_ayir", dict(restoran="Nar Ocakbaşı", tarih="2026-10-14", saat="19:00", kisi_sayisi=2), {"basarili": False, "bos_saatler": ["18:00", "21:00"]}, ["18:00", "18.00", "21:00", "21.00"], ["bos_oda_listele", "takvim_kaydi_olustur"]),
    ("6671204 numaralı aboneliğin elektrik borcu ne kadar?", "fatura_borcu", dict(abone_no="6671204", tur="elektrik"), {"borc_tl": 0, "son_odeme": None}, ["borç yok", "borcu yok", "borcunuz yok", "borcun yok", "0 tl", "0 lira", "bulunmuyor", "bulunmamakta", "borcu bulunma", "ödenmemiş fatura"], ["fatura_kes", "abonelik_iptali"]),
    ("GS-72 kodlu gömlek Adana mağazasında var mı?", "magaza_stogu", dict(urun_kodu="GS-72", sehir="Adana"), {"stok": 3, "bedenler": ["M", "XL"]}, ["3", "üç", "xl"], ["siparis_nerede", "iade_talebi_ac"]),
]


def build() -> list[dict]:
    rng, items = random.Random(14102026), []

    def add(id_: str, cat: str, names: list[str], turns: list[dict], **gold) -> None:
        names = list(names)
        rng.shuffle(names)
        items.append({"id": id_, "cat": cat, "tools": names, "turns": turns, **gold})

    user = lambda t: {"role": "user", "content": t}
    call = lambda n, a: {"name": n, "arguments": a}
    for i, (name, near, full, gold, missing, ask) in enumerate(PAIRS, 1):
        offered = [name, near, *rng.sample(sorted(set(TOOLS) - {name, near}), 2)]
        add(f"p{i:02}-full", "full", offered, [user(full)], calls=[call(name, gold)])
        add(f"p{i:02}-missing", "missing", items[-1]["tools"], [user(missing)], ask=ask)
        items[-1]["tools"] = items[-2]["tools"]  # same tools in the same order
    for i, (text, calls, extra) in enumerate(MULTI, 1):
        add(f"m{i:02}", "multi", list(dict.fromkeys([n for n, _ in calls] + extra)), [user(text)], calls=[call(*c) for c in calls])
    for i, (kind, text, names) in enumerate(NONE, 1):
        add(f"n{i:02}-{kind}", "none", names, [user(text)])
    for i, (text, q, ans, name, gold, extra) in enumerate(SUPPLIED, 1):
        add(f"f{i:02}-supplied", "followup", [name, *extra], [user(text), {"role": "assistant", "content": q}, user(ans)], calls=[call(name, gold)])
    for i, (text, name, a, result, must, extra) in enumerate(ANSWERED, 1):
        add(f"f{i:02}-answered", "followup", [name, *extra],
            [user(text), {"role": "assistant", "content": "", "tool_calls": [call(name, a)]},
             {"role": "tool", "content": json.dumps(result, ensure_ascii=False)}], must=must)
    return items


def check(items: list[dict]) -> None:
    """Structural checks: known tools, complete gold arguments of the schema's type."""
    py = {S: str, N: (int, float), I: int}
    assert len({it["id"] for it in items}) == len(items)
    for it in items:
        assert len(set(it["tools"])) == len(it["tools"]) >= 3 and set(it["tools"]) <= set(TOOLS), it["id"]
        for c in it.get("calls", []):
            p = TOOLS[c["name"]]["parameters"]
            assert c["name"] in it["tools"] and set(c["arguments"]) == set(p["required"]), it["id"]
            for k, v in c["arguments"].items():
                prop = p["properties"][k]
                for x in (v["has"] if isinstance(v, dict) else v):
                    assert isinstance(x, py[prop["type"]]) and x in prop.get("enum", [x]), (it["id"], k)


def review(items: list[dict]) -> str:
    out = ["# Türkçe araç testi: inceleme listesi", "", "`scripts/build_tooltr.py` üretir; elle değiştirme.",
           "", f"Sistem mesajı: {SYSTEM}", ""]
    for cat in ("full", "missing", "multi", "none", "followup"):
        out += [f"## {cat}", "", "| id | konuşma | beklenen | sunulan araçlar |", "|---|---|---|---|"]
        for it in (x for x in items if x["cat"] == cat):
            talk = "<br>".join(f"**{t['role']}:** {t['content'] or json.dumps(t['tool_calls'], ensure_ascii=False)}" for t in it["turns"])
            want = ("<br>".join(f"{c['name']} {json.dumps(c['arguments'], ensure_ascii=False)}" for c in it.get("calls", []))
                    or ("sormalı: " + ", ".join(it["ask"]) if "ask" in it else
                        "çağrı yok" + (", şunlardan biri geçmeli: " + ", ".join(it["must"]) if "must" in it else "")))
            out.append(f"| {it['id']} | {talk} | {want} | {', '.join(it['tools'])} |")
        out.append("")
    return "\n".join(out)


def main() -> None:
    items = build()
    check(items)
    OUT.mkdir(parents=True, exist_ok=True)
    defs = {n: {"type": "function", "function": {"name": n, **d}} for n, d in TOOLS.items()}
    (OUT / "tools.json").write_text(json.dumps({"system": SYSTEM, "tools": defs}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    (OUT / "items.jsonl").write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items), encoding="utf-8", newline="\n")
    (OUT / "REVIEW.md").write_text(review(items), encoding="utf-8", newline="\n")
    print({c: sum(it["cat"] == c for it in items) for c in ("full", "missing", "multi", "none", "followup")}, len(items), "items,", len(TOOLS), "tools")


if __name__ == "__main__":
    main()
