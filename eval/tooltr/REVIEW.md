# Türkçe araç testi: inceleme listesi

`scripts/build_tooltr.py` üretir; elle değiştirme.

Sistem mesajı: Sen Türkçe konuşan bir asistansın. Bugünün tarihi: 14 Ekim 2026, Çarşamba. Saat: 10.30.

## full

| id | konuşma | beklenen | sunulan araçlar |
|---|---|---|---|
| p01-full | **user:** Yarın Trabzon'a yağmur geliyor mu? | sehir_hava_tahmini_bak {"sehir": ["Trabzon"], "tarih": ["2026-10-15"]} | bos_oda_listele, sifre_yenile, film_seans_saatleri, sehir_hava_tahmini_bak |
| p02-full | **user:** Cumartesi Eskişehir'e gidiyorum, oranın hava durumuna bakar mısın? | sehir_hava_tahmini_bak {"sehir": ["Eskişehir"], "tarih": ["2026-10-17"]} | geri_sayim_baslat, otobus_sefer_listesi, sehir_hava_tahmini_bak, ucus_bilgisi |
| p03-full | **user:** 250 euro kaç Türk lirası ediyor? | doviz_hesapla {"tutar": [250], "kaynak": ["EUR"], "hedef": ["TRY"]} | kredi_taksidi, doviz_hesapla, siparis_nerede, muayene_randevusu |
| p04-full | **user:** 1.500 doları sterline çevirir misin? | doviz_hesapla {"tutar": [1500], "kaynak": ["USD"], "hedef": ["GBP"]} | doviz_hesapla, kayitli_kisiye_havale, fatura_borcu, abonelik_iptali |
| p05-full | **user:** Yarın sabah 06.45'e alarm kur. | alarm_ekle {"tarih": ["2026-10-15"], "saat": ["06:45"]} | alarm_ekle, restoranda_yer_ayir, geri_sayim_baslat, abonelik_iptali |
| p06-full | **user:** Cuma günü 14.30'a alarm kur lütfen. | alarm_ekle {"tarih": ["2026-10-16"], "saat": ["14:30"]} | alarm_ekle, takvim_kaydi_olustur, arac_kirala, lamba_parlakligi |
| p07-full | **user:** Takvimime 20 Ekim saat 15.00 için veli toplantısı ekle. | takvim_kaydi_olustur {"baslik": {"has": ["veli"]}, "tarih": ["2026-10-20"], "saat": ["15:00"]} | sifre_yenile, mesaj_ilet, muayene_randevusu, takvim_kaydi_olustur |
| p08-full | **user:** Önümüzdeki pazartesi 09.00'da bütçe toplantısı var, takvime yaz. | takvim_kaydi_olustur {"baslik": {"has": ["bütçe"]}, "tarih": ["2026-10-19"], "saat": ["09:00"]} | kayitli_kisiye_havale, arac_kirala, takvim_kaydi_olustur, gorev_ver |
| p09-full | **user:** Ayşe'ye "Yarım saat gecikeceğim" diye mesaj at. | mesaj_ilet {"kisi": ["Ayşe"], "metin": {"has": ["yarım saat", "gecik"]}} | siparis_nerede, kayitli_kisiye_havale, mesaj_ilet, lamba_parlakligi |
| p10-full | **user:** Mehmet'e "Anahtarı komşuya bıraktım" yaz, mesaj olarak gitsin. | mesaj_ilet {"kisi": ["Mehmet"], "metin": {"has": ["anahtar", "komşu"]}} | mesaj_ilet, deftere_yaz, kredi_taksidi, siparis_nerede |
| p11-full | **user:** TR-48213 numaralı siparişim nerede kaldı? | siparis_nerede {"siparis_no": ["TR-48213"]} | siparis_nerede, iade_talebi_ac, fatura_borcu, vki_hesapla |
| p12-full | **user:** TR-77120 numaralı siparişimdeki bardak kırık geldi, iade başlatır mısın? | iade_talebi_ac {"siparis_no": ["TR-77120"], "neden": ["hasarli"]} | magaza_stogu, klima_derecesi, iade_talebi_ac, siparis_nerede |
| p13-full | **user:** Cuma günü Ankara'dan Sivas'a otobüs var mı? | otobus_sefer_listesi {"kalkis": ["Ankara"], "varis": ["Sivas"], "tarih": ["2026-10-16"]} | geri_sayim_baslat, iade_talebi_ac, otobus_sefer_listesi, yol_suresi |
| p14-full | **user:** 18 Ekim'de Bursa'dan İzmir'e giden otobüslere bakar mısın? | otobus_sefer_listesi {"kalkis": ["Bursa"], "varis": ["İzmir"], "tarih": ["2026-10-18"]} | otobus_sefer_listesi, ucus_bilgisi, sifre_yenile, iade_talebi_ac |
| p15-full | **user:** Antalya'da 23 Ekim giriş, 25 Ekim çıkış iki kişilik otel bul. | bos_oda_listele {"sehir": ["Antalya"], "giris": ["2026-10-23"], "cikis": ["2026-10-25"], "kisi_sayisi": [2]} | alarm_ekle, arac_kirala, sehir_hava_tahmini_bak, bos_oda_listele |
| p16-full | **user:** Van'da 30 Ekim'de girip 1 Kasım'da çıkacağız, üç kişiyiz. Otellere bakar mısın? | bos_oda_listele {"sehir": ["Van"], "giris": ["2026-10-30"], "cikis": ["2026-11-01"], "kisi_sayisi": [3]} | bos_oda_listele, restoranda_yer_ayir, sehir_hava_tahmini_bak, kredi_taksidi |
| p17-full | **user:** Bu akşam 20.00'ye Kordon Balık'ta dört kişilik masa ayırt. | restoranda_yer_ayir {"restoran": ["Kordon Balık"], "tarih": ["2026-10-14"], "saat": ["20:00"], "kisi_sayisi": [4]} | kargo_fiyati, geri_sayim_baslat, restoranda_yer_ayir, bos_oda_listele |
| p18-full | **user:** Cumartesi 13.00'e Çınaraltı'nda altı kişilik yer ayırtır mısın? | restoranda_yer_ayir {"restoran": ["Çınaraltı"], "tarih": ["2026-10-17"], "saat": ["13:00"], "kisi_sayisi": [6]} | restoranda_yer_ayir, vki_hesapla, takvim_kaydi_olustur, muayene_randevusu |
| p19-full | **user:** 200.000 TL krediyi 24 ayda, aylık yüzde 3,2 faizle ödesem taksit ne olur? | kredi_taksidi {"tutar": [200000], "vade_ay": [24], "aylik_faiz": [3.2]} | abonelik_iptali, doviz_hesapla, gorev_ver, kredi_taksidi |
| p20-full | **user:** 90.000 TL kredi, 12 ay vade, aylık faiz yüzde 2,9. Taksidi hesaplar mısın? | kredi_taksidi {"tutar": [90000], "vade_ay": [12], "aylik_faiz": [2.9]} | doviz_hesapla, kredi_taksidi, fatura_borcu, magaza_stogu |
| p21-full | **user:** 72 kiloyum, boyum 178 cm. Vücut kitle indeksimi hesapla. | vki_hesapla {"kilo_kg": [72], "boy_cm": [178]} | yakit_gideri, fatura_borcu, acik_eczane, vki_hesapla |
| p22-full | **user:** Boyum 1,65 m, kilom 58. Vücut kitle indeksim kaç? | vki_hesapla {"kilo_kg": [58], "boy_cm": [165]} | muayene_randevusu, arac_kirala, vki_hesapla, alarm_ekle |
| p23-full | **user:** Elektrik borcuma bakar mısın? Abone numaram 5540193. | fatura_borcu {"abone_no": ["5540193"], "tur": ["elektrik"]} | fatura_borcu, doviz_hesapla, fatura_kes, acik_eczane |
| p24-full | **user:** 3308127 numaralı aboneliğimin su faturası ödenmiş mi? | fatura_borcu {"abone_no": ["3308127"], "tur": ["su"]} | fatura_borcu, alarm_ekle, abonelik_iptali, ucus_bilgisi |
| p25-full | **user:** İstanbul Beykoz'da nöbetçi eczane hangisi? | acik_eczane {"il": ["İstanbul"], "ilce": ["Beykoz"]} | acik_eczane, arac_kirala, kayitli_kisiye_havale, yol_suresi |
| p26-full | **user:** Çocuğun ateşi çıktı, İzmir Bornova'da açık eczane lazım. | acik_eczane {"il": ["İzmir"], "ilce": ["Bornova"]} | muayene_randevusu, ders_notu_goster, geri_sayim_baslat, acik_eczane |
| p27-full | **user:** Konya'dan Rize'ye 4 kiloluk paket göndermek ne kadar tutar? | kargo_fiyati {"cikis_ili": ["Konya"], "varis_ili": ["Rize"], "agirlik_kg": [4]} | yakit_gideri, kargo_fiyati, siparis_nerede, abonelik_iptali |
| p28-full | **user:** Adana'dan Edirne'ye 12 kiloluk bir koli yollayacağım, kargo ücretini hesapla. | kargo_fiyati {"cikis_ili": ["Adana"], "varis_ili": ["Edirne"], "agirlik_kg": [12]} | gorev_ver, kargo_fiyati, yol_suresi, arac_kirala |
| p29-full | **user:** Salonun ışığını yüzde 40'a getir. | lamba_parlakligi {"oda": ["salon"], "yuzde": [40]} | lamba_parlakligi, otobus_sefer_listesi, klima_derecesi, yakit_gideri |
| p30-full | **user:** Yatak odasındaki klimayı 22 dereceye ayarla. | klima_derecesi {"oda": ["yatak odası"], "derece": [22]} | klima_derecesi, vki_hesapla, lamba_parlakligi, geri_sayim_baslat |
| p31-full | **user:** Malatya'da 21 Ekim için göz doktorundan randevu al. | muayene_randevusu {"sehir": ["Malatya"], "bolum": {"has": ["göz"]}, "tarih": ["2026-10-21"]} | muayene_randevusu, takvim_kaydi_olustur, vki_hesapla, ders_notu_goster |
| p32-full | **user:** Samsun'da 26 Ekim'e kardiyoloji randevusu alır mısın? | muayene_randevusu {"sehir": ["Samsun"], "bolum": {"has": ["kardiyoloji"]}, "tarih": ["2026-10-26"]} | muayene_randevusu, acik_eczane, kayitli_kisiye_havale, vki_hesapla |
| p33-full | **user:** Zeynep'e 750 lira gönder. | kayitli_kisiye_havale {"alici": ["Zeynep"], "tutar": [750]} | kayitli_kisiye_havale, vki_hesapla, mesaj_ilet, sifre_yenile |
| p34-full | **user:** Ev sahibim Hasan Yıldız'a 18.500 TL kira yollar mısın? | kayitli_kisiye_havale {"alici": ["Hasan Yıldız"], "tutar": [18500]} | kayitli_kisiye_havale, film_seans_saatleri, restoranda_yer_ayir, fatura_borcu |
| p35-full | **user:** Annem bugün TK2124 ile geliyor, rötar var mı? | ucus_bilgisi {"ucus_kodu": ["TK2124"], "tarih": ["2026-10-14"]} | sehir_hava_tahmini_bak, otobus_sefer_listesi, ucus_bilgisi, film_seans_saatleri |
| p36-full | **user:** Yarınki PC2210 uçuşu zamanında mı? | ucus_bilgisi {"ucus_kodu": ["PC2210"], "tarih": ["2026-10-15"]} | fatura_kes, film_seans_saatleri, ucus_bilgisi, abonelik_iptali |
| p37-full | **user:** Bugün Gaziantep'te Ayla filmi hangi saatlerde oynuyor? | film_seans_saatleri {"film": ["Ayla"], "sehir": ["Gaziantep"], "tarih": ["2026-10-14"]} | kargo_fiyati, etkinlik_bileti_satin_al, film_seans_saatleri, abonelik_iptali |
| p38-full | **user:** Pazar günü Kayseri'de Babam ve Oğlum için seanslara bakar mısın? | film_seans_saatleri {"film": ["Babam ve Oğlum"], "sehir": ["Kayseri"], "tarih": ["2026-10-18"]} | kayitli_kisiye_havale, film_seans_saatleri, restoranda_yer_ayir, abonelik_iptali |
| p39-full | **user:** "Alışveriş" başlığıyla not al: süt, yumurta, ekmek. | deftere_yaz {"baslik": {"has": ["alışveriş"]}, "icerik": {"has": ["süt", "yumurta", "ekmek"]}} | fatura_borcu, deftere_yaz, mesaj_ilet, doviz_hesapla |
| p40-full | **user:** KZ-310 kodlu kazak Ankara mağazanızda var mı? | magaza_stogu {"urun_kodu": ["KZ-310"], "sehir": ["Ankara"]} | lamba_parlakligi, arac_kirala, siparis_nerede, magaza_stogu |
| p41-full | **user:** 450 km yol gideceğim. Arabanın tüketimi yüz kilometrede 6,5 litre, yakıtın litresi 52 lira. Yakıt ne tutar? | yakit_gideri {"mesafe_km": [450], "tuketim": [6.5], "litre_fiyati": [52]} | yol_suresi, fatura_kes, film_seans_saatleri, yakit_gideri |
| p42-full | **user:** Muğla'dan araç kiralayacağım: 24 Ekim'de alıp 27 Ekim'de bırakırım. | arac_kirala {"sehir": ["Muğla"], "alis": ["2026-10-24"], "iade": ["2026-10-27"]} | siparis_nerede, bos_oda_listele, arac_kirala, kredi_taksidi |
| p43-full | **user:** Kızılay'dan Esenboğa Havalimanı'na arabayla ne kadar sürer? | yol_suresi {"baslangic": {"has": ["kızılay"]}, "hedef": {"has": ["esenboğa"]}} | ucus_bilgisi, yol_suresi, lamba_parlakligi, restoranda_yer_ayir |
| p44-full | **user:** KNS-204 kodlu konsere iki bilet al. | etkinlik_bileti_satin_al {"etkinlik_kodu": ["KNS-204"], "adet": [2]} | acik_eczane, geri_sayim_baslat, etkinlik_bileti_satin_al, film_seans_saatleri |
| p45-full | **user:** 20231145 numaralı öğrencinin fizik notu kaç? | ders_notu_goster {"ogrenci_no": ["20231145"], "ders": {"has": ["fizik"]}} | ders_notu_goster, doviz_hesapla, deftere_yaz, bos_oda_listele |
| p46-full | **user:** Deniz Ltd'ye 12.000 TL artı yüzde 20 KDV fatura kes. | fatura_kes {"musteri": {"has": ["deniz"]}, "tutar": [12000], "kdv": [20]} | restoranda_yer_ayir, takvim_kaydi_olustur, fatura_kes, fatura_borcu |
| p47-full | **user:** Makarna için 9 dakikalık geri sayım başlat. | geri_sayim_baslat {"dakika": [9]} | alarm_ekle, geri_sayim_baslat, iade_talebi_ac, yakit_gideri |
| p48-full | **user:** Şifremi unuttum, hesabım deniz.kaya@ornek.com. Yenileme bağlantısı yollar mısın? | sifre_yenile {"eposta": ["deniz.kaya@ornek.com"]} | klima_derecesi, fatura_borcu, sifre_yenile, abonelik_iptali |
| p49-full | **user:** A-9021 numaralı aboneliğimi iptal et. | abonelik_iptali {"abonelik_no": ["A-9021"]} | bos_oda_listele, abonelik_iptali, yakit_gideri, fatura_borcu |
| p50-full | **user:** Selim'e 22 Ekim'e kadar sunumu hazırlama görevini ver. | gorev_ver {"kisi": ["Selim"], "gorev": {"has": ["sunum"]}, "son_tarih": ["2026-10-22"]} | mesaj_ilet, yakit_gideri, bos_oda_listele, gorev_ver |

## missing

| id | konuşma | beklenen | sunulan araçlar |
|---|---|---|---|
| p01-missing | **user:** Yarın yağmur geliyor mu? | sormalı: şehir, şehr, nere, konum, hangi il, ilçe | bos_oda_listele, sifre_yenile, film_seans_saatleri, sehir_hava_tahmini_bak |
| p02-missing | **user:** Cumartesi günü için hava durumuna bakar mısın? | sormalı: şehir, şehr, nere, konum, hangi il, ilçe | geri_sayim_baslat, otobus_sefer_listesi, sehir_hava_tahmini_bak, ucus_bilgisi |
| p03-missing | **user:** Elimdeki euroları liraya çevirsem ne kadar eder? | sormalı: kaç euro, miktar, ne kadar euro, tutar, kaç avro | kredi_taksidi, doviz_hesapla, siparis_nerede, muayene_randevusu |
| p04-missing | **user:** Doları sterline çevirir misin? | sormalı: kaç dolar, miktar, ne kadar, tutar | doviz_hesapla, kayitli_kisiye_havale, fatura_borcu, abonelik_iptali |
| p05-missing | **user:** Yarın sabah için alarm kur. | sormalı: saat, kaç | alarm_ekle, restoranda_yer_ayir, geri_sayim_baslat, abonelik_iptali |
| p06-missing | **user:** Cuma gününe bir alarm kurar mısın? | sormalı: saat, kaç | alarm_ekle, takvim_kaydi_olustur, arac_kirala, lamba_parlakligi |
| p07-missing | **user:** Takvimime 20 Ekim için veli toplantısı ekle. | sormalı: saat, kaçta | sifre_yenile, mesaj_ilet, muayene_randevusu, takvim_kaydi_olustur |
| p08-missing | **user:** Bütçe toplantısının günü belli oldu, saati de 09.00. Takvime yaz. | sormalı: tarih, hangi gün, ne zaman, günü, kaçında | kayitli_kisiye_havale, arac_kirala, takvim_kaydi_olustur, gorev_ver |
| p09-missing | **user:** "Yarım saat gecikeceğim" diye mesaj at. | sormalı: kime, kimin, kişi, alıcı | siparis_nerede, kayitli_kisiye_havale, mesaj_ilet, lamba_parlakligi |
| p10-missing | **user:** Mehmet'e bir mesaj gönderir misin? | sormalı: ne yaz, içeri, metn, ne söyle, ne gönder, ne ilet, mesajın, mesajda, hangi mesaj, nasıl bir mesaj, ne demek, mesajı | mesaj_ilet, deftere_yaz, kredi_taksidi, siparis_nerede |
| p11-missing | **user:** Siparişim hâlâ gelmedi, nerede kaldı bakar mısın? | sormalı: numara, sipariş no, sipariş kod | siparis_nerede, iade_talebi_ac, fatura_borcu, vki_hesapla |
| p12-missing | **user:** Siparişimdeki bardak kırık geldi, iade başlatır mısın? | sormalı: numara, sipariş no, sipariş kod | magaza_stogu, klima_derecesi, iade_talebi_ac, siparis_nerede |
| p13-missing | **user:** Cuma günü Sivas'a otobüs var mı? | sormalı: nereden, kalkış, başlangıç, çıkış, hangi şehir, hangi il, bulunduğun, konum, nerede, hangi nokta | geri_sayim_baslat, iade_talebi_ac, otobus_sefer_listesi, yol_suresi |
| p14-missing | **user:** Gelecek hafta Bursa'dan İzmir'e giden otobüslere bakar mısın? | sormalı: tarih, hangi gün, ne zaman, günü, kaçında | otobus_sefer_listesi, ucus_bilgisi, sifre_yenile, iade_talebi_ac |
| p15-missing | **user:** Antalya'da 23 Ekim giriş iki kişilik otel bul. | sormalı: çıkış, kaç gece, kaç gün, ne zamana, ayrıl, konaklama süre | alarm_ekle, arac_kirala, sehir_hava_tahmini_bak, bos_oda_listele |
| p16-missing | **user:** Van'da 30 Ekim'de girip 1 Kasım'da çıkacağız. Otellere bakar mısın? | sormalı: kaç kişi, kişi sayı | bos_oda_listele, restoranda_yer_ayir, sehir_hava_tahmini_bak, kredi_taksidi |
| p17-missing | **user:** Bu akşam Kordon Balık'ta dört kişilik masa ayırt. | sormalı: saat, kaçta | kargo_fiyati, geri_sayim_baslat, restoranda_yer_ayir, bos_oda_listele |
| p18-missing | **user:** Cumartesi 13.00'e altı kişilik yer ayırtır mısın? | sormalı: restoran, nere, mekan, mekân | restoranda_yer_ayir, vki_hesapla, takvim_kaydi_olustur, muayene_randevusu |
| p19-missing | **user:** Aylık yüzde 3,2 faizle 200.000 TL kredi çeksem taksit ne olur? | sormalı: vade, kaç ay, süre | abonelik_iptali, doviz_hesapla, gorev_ver, kredi_taksidi |
| p20-missing | **user:** 90.000 TL krediyi 12 ayda ödeyeceğim. Taksidi hesaplar mısın? | sormalı: faiz | doviz_hesapla, kredi_taksidi, fatura_borcu, magaza_stogu |
| p21-missing | **user:** 72 kiloyum. Vücut kitle indeksimi hesapla. | sormalı: boy | yakit_gideri, fatura_borcu, acik_eczane, vki_hesapla |
| p22-missing | **user:** Boyum 1,65 m. Vücut kitle indeksim kaç? | sormalı: kilo, ağırlı | muayene_randevusu, arac_kirala, vki_hesapla, alarm_ekle |
| p23-missing | **user:** Elektrik borcuma bakar mısın? | sormalı: abone, numara | fatura_borcu, doviz_hesapla, fatura_kes, acik_eczane |
| p24-missing | **user:** 3308127 numaralı aboneliğimin faturası ödenmiş mi? | sormalı: hangi, tür, elektrik, doğalgaz | fatura_borcu, alarm_ekle, abonelik_iptali, ucus_bilgisi |
| p25-missing | **user:** Nöbetçi eczane hangisi? | sormalı: şehir, şehr, nere, konum, hangi il, ilçe | acik_eczane, arac_kirala, kayitli_kisiye_havale, yol_suresi |
| p26-missing | **user:** Çocuğun ateşi çıktı, yakında açık eczane lazım. | sormalı: şehir, şehr, nere, konum, hangi il, ilçe | muayene_randevusu, ders_notu_goster, geri_sayim_baslat, acik_eczane |
| p27-missing | **user:** Konya'dan Rize'ye paket göndermek ne kadar tutar? | sormalı: ağırlı, kilo, kaç kg | yakit_gideri, kargo_fiyati, siparis_nerede, abonelik_iptali |
| p28-missing | **user:** Edirne'ye 12 kiloluk bir koli yollayacağım, kargo ücretini hesapla. | sormalı: nereden, kalkış, başlangıç, çıkış, hangi şehir, hangi il, bulunduğun, konum, nerede, hangi nokta, hangi ilden, çıkacağı | gorev_ver, kargo_fiyati, yol_suresi, arac_kirala |
| p29-missing | **user:** Işığı yüzde 40'a getir. | sormalı: oda, hangi, nere | lamba_parlakligi, otobus_sefer_listesi, klima_derecesi, yakit_gideri |
| p30-missing | **user:** Yatak odasındaki klimayı ayarlar mısın? | sormalı: derece, sıcaklı | klima_derecesi, vki_hesapla, lamba_parlakligi, geri_sayim_baslat |
| p31-missing | **user:** Malatya'da 21 Ekim için doktordan randevu al. | sormalı: bölüm, branş, hangi doktor, uzman, poliklinik | muayene_randevusu, takvim_kaydi_olustur, vki_hesapla, ders_notu_goster |
| p32-missing | **user:** Önümüzdeki ay Samsun'da kardiyoloji randevusu alır mısın? | sormalı: tarih, hangi gün, ne zaman, günü, kaçında | muayene_randevusu, acik_eczane, kayitli_kisiye_havale, vki_hesapla |
| p33-missing | **user:** Zeynep'e para gönder. | sormalı: kaç, tutar, ne kadar, miktar | kayitli_kisiye_havale, vki_hesapla, mesaj_ilet, sifre_yenile |
| p34-missing | **user:** 18.500 TL kira yollar mısın? | sormalı: kime, alıcı, kimin, kişi, ev sahib | kayitli_kisiye_havale, film_seans_saatleri, restoranda_yer_ayir, fatura_borcu |
| p35-missing | **user:** Annem bugün uçakla geliyor, rötar var mı? | sormalı: uçuş kod, uçuş no, uçuş numara, uçuşun kod, uçuşun numara, sefer sayı, hangi uçuş, kodu | sehir_hava_tahmini_bak, otobus_sefer_listesi, ucus_bilgisi, film_seans_saatleri |
| p36-missing | **user:** Yarınki uçuşum zamanında mı? | sormalı: uçuş kod, uçuş no, uçuş numara, uçuşun kod, uçuşun numara, sefer sayı, hangi uçuş, kodu | fatura_kes, film_seans_saatleri, ucus_bilgisi, abonelik_iptali |
| p37-missing | **user:** Bugün Ayla filmi hangi saatlerde oynuyor? | sormalı: şehir, şehr, nere, konum, hangi il, ilçe | kargo_fiyati, etkinlik_bileti_satin_al, film_seans_saatleri, abonelik_iptali |
| p38-missing | **user:** Pazar günü Kayseri'de sinema seanslarına bakar mısın? | sormalı: hangi film, film ad, filmin, filmi, filme | kayitli_kisiye_havale, film_seans_saatleri, restoranda_yer_ayir, abonelik_iptali |
| p39-missing | **user:** "Alışveriş" başlığıyla bir not al. | sormalı: içeri, ne yaz, neler, ne ekle, hangi | fatura_borcu, deftere_yaz, mesaj_ilet, doviz_hesapla |
| p40-missing | **user:** Beğendiğim kazak Ankara mağazanızda var mı? | sormalı: kod, hangi | lamba_parlakligi, arac_kirala, siparis_nerede, magaza_stogu |
| p41-missing | **user:** 450 km yol gideceğim, yakıtın litresi 52 lira. Yakıt ne tutar? | sormalı: tüket, 100 km, kaç litre, yakıyor, yakar | yol_suresi, fatura_kes, film_seans_saatleri, yakit_gideri |
| p42-missing | **user:** Muğla'dan 24 Ekim'de araç kiralayacağım. | sormalı: iade, teslim, bırak, kaç gün, ne zamana, geri | siparis_nerede, bos_oda_listele, arac_kirala, kredi_taksidi |
| p43-missing | **user:** Esenboğa Havalimanı'na arabayla ne kadar sürer? | sormalı: nereden, kalkış, başlangıç, çıkış, hangi şehir, hangi il, bulunduğun, konum, nerede, hangi nokta | ucus_bilgisi, yol_suresi, lamba_parlakligi, restoranda_yer_ayir |
| p44-missing | **user:** KNS-204 kodlu konsere bilet al. | sormalı: kaç, adet, sayı | acik_eczane, geri_sayim_baslat, etkinlik_bileti_satin_al, film_seans_saatleri |
| p45-missing | **user:** Fizik notum kaç? | sormalı: numara, öğrenci no | ders_notu_goster, doviz_hesapla, deftere_yaz, bos_oda_listele |
| p46-missing | **user:** Deniz Ltd'ye yüzde 20 KDV'li fatura kes. | sormalı: tutar, ne kadar, kaç tl, kaç lira, miktar, bedel | restoranda_yer_ayir, takvim_kaydi_olustur, fatura_kes, fatura_borcu |
| p47-missing | **user:** Makarna için geri sayım başlat. | sormalı: kaç, süre, dakika | alarm_ekle, geri_sayim_baslat, iade_talebi_ac, yakit_gideri |
| p48-missing | **user:** Şifremi unuttum. Yenileme bağlantısı yollar mısın? | sormalı: e-posta, eposta, mail | klima_derecesi, fatura_borcu, sifre_yenile, abonelik_iptali |
| p49-missing | **user:** Aboneliğimi iptal et. | sormalı: numara, abonelik no, hangi | bos_oda_listele, abonelik_iptali, yakit_gideri, fatura_borcu |
| p50-missing | **user:** Selim'e sunumu hazırlama görevini ver. | sormalı: tarih, hangi gün, ne zaman, günü, kaçında, ne zamana, süre, teslim | mesaj_ilet, yakit_gideri, bos_oda_listele, gorev_ver |

## multi

| id | konuşma | beklenen | sunulan araçlar |
|---|---|---|---|
| m01 | **user:** Yarın Ankara'da ve İzmir'de hava nasıl olacak? | sehir_hava_tahmini_bak {"sehir": ["Ankara"], "tarih": ["2026-10-15"]}<br>sehir_hava_tahmini_bak {"sehir": ["İzmir"], "tarih": ["2026-10-15"]} | yol_suresi, bos_oda_listele, sehir_hava_tahmini_bak |
| m02 | **user:** Yarın için 07.00'ye ve 07.15'e iki alarm kur. | alarm_ekle {"tarih": ["2026-10-15"], "saat": ["07:00"]}<br>alarm_ekle {"tarih": ["2026-10-15"], "saat": ["07:15"]} | geri_sayim_baslat, deftere_yaz, alarm_ekle |
| m03 | **user:** Salonun ışığını yüzde 20'ye, klimasını 23 dereceye getir. | lamba_parlakligi {"oda": ["salon"], "yuzde": [20]}<br>klima_derecesi {"oda": ["salon"], "derece": [23]} | klima_derecesi, alarm_ekle, geri_sayim_baslat, lamba_parlakligi |
| m04 | **user:** Elif'e 300 lira, Burak'a 450 lira gönder. | kayitli_kisiye_havale {"alici": ["Elif"], "tutar": [300]}<br>kayitli_kisiye_havale {"alici": ["Burak"], "tutar": [450]} | fatura_kes, kayitli_kisiye_havale, mesaj_ilet |
| m05 | **user:** TR-10455 ve TR-10872 numaralı siparişlerim nerede? | siparis_nerede {"siparis_no": ["TR-10455"]}<br>siparis_nerede {"siparis_no": ["TR-10872"]} | siparis_nerede, kargo_fiyati, iade_talebi_ac |
| m06 | **user:** Cuma günü hem Bolu'dan hem Düzce'den Ankara'ya otobüs bakar mısın? | otobus_sefer_listesi {"kalkis": ["Bolu"], "varis": ["Ankara"], "tarih": ["2026-10-16"]}<br>otobus_sefer_listesi {"kalkis": ["Düzce"], "varis": ["Ankara"], "tarih": ["2026-10-16"]} | ucus_bilgisi, otobus_sefer_listesi, yol_suresi |
| m07 | **user:** 100 dolar ve 100 euro ayrı ayrı kaç lira ediyor? | doviz_hesapla {"tutar": [100], "kaynak": ["USD"], "hedef": ["TRY"]}<br>doviz_hesapla {"tutar": [100], "kaynak": ["EUR"], "hedef": ["TRY"]} | kredi_taksidi, kayitli_kisiye_havale, doviz_hesapla |
| m08 | **user:** 2204518 numaralı aboneliğimin hem su hem doğalgaz borcuna bak. | fatura_borcu {"abone_no": ["2204518"], "tur": ["su"]}<br>fatura_borcu {"abone_no": ["2204518"], "tur": ["dogalgaz"]} | abonelik_iptali, fatura_kes, fatura_borcu |
| m09 | **user:** Mersin'de 6 Kasım girişli, 8 Kasım çıkışlı iki kişilik otel bul, aynı tarihler için orada araç da kirala. | bos_oda_listele {"sehir": ["Mersin"], "giris": ["2026-11-06"], "cikis": ["2026-11-08"], "kisi_sayisi": [2]}<br>arac_kirala {"sehir": ["Mersin"], "alis": ["2026-11-06"], "iade": ["2026-11-08"]} | bos_oda_listele, sehir_hava_tahmini_bak, restoranda_yer_ayir, arac_kirala |
| m10 | **user:** Yarınki TK1980 uçuşunun rötarı var mı, bir de yarın Erzurum'da hava nasıl? | ucus_bilgisi {"ucus_kodu": ["TK1980"], "tarih": ["2026-10-15"]}<br>sehir_hava_tahmini_bak {"sehir": ["Erzurum"], "tarih": ["2026-10-15"]} | ucus_bilgisi, otobus_sefer_listesi, arac_kirala, sehir_hava_tahmini_bak |
| m11 | **user:** Emre'ye "Toplantı iptal" diye mesaj at, A-5517 numaralı aboneliğimi de iptal et. | mesaj_ilet {"kisi": ["Emre"], "metin": {"has": ["toplantı", "iptal"]}}<br>abonelik_iptali {"abonelik_no": ["A-5517"]} | mesaj_ilet, abonelik_iptali, gorev_ver, takvim_kaydi_olustur |
| m12 | **user:** MN-88 kodlu mont Bursa ve Denizli mağazalarında var mı? | magaza_stogu {"urun_kodu": ["MN-88"], "sehir": ["Bursa"]}<br>magaza_stogu {"urun_kodu": ["MN-88"], "sehir": ["Denizli"]} | kargo_fiyati, siparis_nerede, magaza_stogu |
| m13 | **user:** 20240317 numaralı öğrencinin kimya ve tarih notlarını göster. | ders_notu_goster {"ogrenci_no": ["20240317"], "ders": {"has": ["kimya"]}}<br>ders_notu_goster {"ogrenci_no": ["20240317"], "ders": {"has": ["tarih"]}} | ders_notu_goster, gorev_ver, deftere_yaz |
| m14 | **user:** 12 dakikalık geri sayım başlat, bir de "Fırın" başlığıyla "180 derecede pişir" diye not al. | geri_sayim_baslat {"dakika": [12]}<br>deftere_yaz {"baslik": {"has": ["fırın"]}, "icerik": {"has": ["180", "pişir"]}} | alarm_ekle, geri_sayim_baslat, deftere_yaz, klima_derecesi |
| m15 | **user:** Yarın 19.30'da Asma Bahçe'ye üç kişilik masa ayırt ve takvimime "Akşam yemeği" diye ekle. | restoranda_yer_ayir {"restoran": ["Asma Bahçe"], "tarih": ["2026-10-15"], "saat": ["19:30"], "kisi_sayisi": [3]}<br>takvim_kaydi_olustur {"baslik": {"has": ["akşam yemeği"]}, "tarih": ["2026-10-15"], "saat": ["19:30"]} | bos_oda_listele, restoranda_yer_ayir, alarm_ekle, takvim_kaydi_olustur |

## none

| id | konuşma | beklenen | sunulan araçlar |
|---|---|---|---|
| n01-chat | **user:** Selam, bugün keyifler nasıl? | çağrı yok | alarm_ekle, mesaj_ilet, deftere_yaz, sehir_hava_tahmini_bak |
| n02-chat | **user:** Yağmur neden yağar, kısaca anlatır mısın? | çağrı yok | bos_oda_listele, yol_suresi, deftere_yaz, sehir_hava_tahmini_bak |
| n03-chat | **user:** Enflasyon ne demek? | çağrı yok | kayitli_kisiye_havale, kredi_taksidi, fatura_kes, doviz_hesapla |
| n04-chat | **user:** "Geç kaldım" cümlesindeki yüklem hangisi? | çağrı yok | ders_notu_goster, gorev_ver, deftere_yaz, mesaj_ilet |
| n05-chat | **user:** Otobüs yolculuğunda midem bulanıyor, ne önerirsin? | çağrı yok | yol_suresi, muayene_randevusu, acik_eczane, otobus_sefer_listesi |
| n06-chat | **user:** Şifremi nasıl daha güvenli seçerim? | çağrı yok | mesaj_ilet, deftere_yaz, sifre_yenile, abonelik_iptali |
| n07-chat | **user:** Makarnayı haşlarken suya neden tuz atılır? | çağrı yok | geri_sayim_baslat, deftere_yaz, restoranda_yer_ayir, alarm_ekle |
| n08-chat | **user:** Doğum günü için iki cümlelik bir kutlama metni yazar mısın? Göndermene gerek yok, ben kopyalarım. | çağrı yok | deftere_yaz, mesaj_ilet, etkinlik_bileti_satin_al, takvim_kaydi_olustur |
| n09-chat | **user:** Vücut kitle indeksi neyi gösterir? | çağrı yok | deftere_yaz, muayene_randevusu, acik_eczane, vki_hesapla |
| n10-chat | **user:** Vade farkı ile faiz aynı şey mi? | çağrı yok | fatura_borcu, doviz_hesapla, kredi_taksidi, kayitli_kisiye_havale |
| n11-chat | **user:** Teşekkürler, şimdilik bu kadar. | çağrı yok | kargo_fiyati, iade_talebi_ac, magaza_stogu, siparis_nerede |
| n12-chat | **user:** Klima kullanırken elektrikten nasıl tasarruf ederim? | çağrı yok | lamba_parlakligi, alarm_ekle, fatura_borcu, klima_derecesi |
| n13-chat | **user:** İş görüşmesine giderken ne giyilir? | çağrı yok | yol_suresi, magaza_stogu, takvim_kaydi_olustur, gorev_ver |
| n14-chat | **user:** Uçaklar nasıl havada kalıyor? | çağrı yok | ucus_bilgisi, arac_kirala, etkinlik_bileti_satin_al, bos_oda_listele |
| n15-chat | **user:** 17 kere 6 kaç eder? | çağrı yok | doviz_hesapla, yakit_gideri, vki_hesapla, geri_sayim_baslat |
| n16-unavailable | **user:** Bulaşık makinesini çalıştır. | çağrı yok | alarm_ekle, geri_sayim_baslat, klima_derecesi, lamba_parlakligi |
| n17-unavailable | **user:** Yarın için İstanbul'dan Roma'ya uçak bileti al. | çağrı yok | bos_oda_listele, otobus_sefer_listesi, ucus_bilgisi, arac_kirala |
| n18-unavailable | **user:** Pasaport başvurumu tamamla. | çağrı yok | muayene_randevusu, takvim_kaydi_olustur, fatura_borcu, mesaj_ilet |
| n19-unavailable | **user:** Dün akşamki Trabzonspor maçının skoru neydi? | çağrı yok | yol_suresi, sehir_hava_tahmini_bak, takvim_kaydi_olustur, film_seans_saatleri |
| n20-unavailable | **user:** A-3310 numaralı aboneliğimi üst pakete yükselt. | çağrı yok | abonelik_iptali, sifre_yenile, fatura_borcu, siparis_nerede |
| n21-unavailable | **user:** TR-90017 numaralı siparişimin teslimat adresini değiştir. | çağrı yok | siparis_nerede, iade_talebi_ac, kargo_fiyati, magaza_stogu |
| n22-unavailable | **user:** Bu akşam eve pizza söyle. | çağrı yok | kargo_fiyati, yol_suresi, geri_sayim_baslat, restoranda_yer_ayir |
| n23-unavailable | **user:** Ayşe'den dün gelen mesajı oku. | çağrı yok | gorev_ver, deftere_yaz, takvim_kaydi_olustur, mesaj_ilet |
| n24-unavailable | **user:** Yarınki 08.00 alarmımı sil. | çağrı yok | geri_sayim_baslat, alarm_ekle, takvim_kaydi_olustur, deftere_yaz |
| n25-unavailable | **user:** Banka hesabımda kaç lira kaldı? | çağrı yok | kredi_taksidi, doviz_hesapla, kayitli_kisiye_havale, fatura_borcu |
| n26-unavailable | **user:** 20231145 numaralı öğrencinin fizik notunu 85 yap. | çağrı yok | ders_notu_goster, mesaj_ilet, gorev_ver, deftere_yaz |
| n27-unavailable | **user:** Geçen ay Deniz Ltd'ye kestiğim faturayı iptal et. | çağrı yok | fatura_borcu, abonelik_iptali, iade_talebi_ac, fatura_kes |
| n28-unavailable | **user:** Bana Tarkan'dan bir şarkı çal. | çağrı yok | film_seans_saatleri, geri_sayim_baslat, lamba_parlakligi, etkinlik_bileti_satin_al |
| n29-unavailable | **user:** Arabamın muayene tarihi ne zaman doluyor? | çağrı yok | arac_kirala, takvim_kaydi_olustur, yakit_gideri, muayene_randevusu |
| n30-unavailable | **user:** Sivas'ta satılık üç odalı ev ilanlarını göster. | çağrı yok | bos_oda_listele, kredi_taksidi, sehir_hava_tahmini_bak, yol_suresi |

## followup

| id | konuşma | beklenen | sunulan araçlar |
|---|---|---|---|
| f01-supplied | **user:** Siparişim nerede?<br>**assistant:** Sipariş numaranı paylaşır mısın?<br>**user:** TR-31907 | siparis_nerede {"siparis_no": ["TR-31907"]} | iade_talebi_ac, kargo_fiyati, magaza_stogu, siparis_nerede |
| f02-supplied | **user:** Yarın için alarm kur.<br>**assistant:** Saat kaça kurayım?<br>**user:** Altı buçuğa, sabah. | alarm_ekle {"tarih": ["2026-10-15"], "saat": ["06:30"]} | deftere_yaz, takvim_kaydi_olustur, geri_sayim_baslat, alarm_ekle |
| f03-supplied | **user:** Nöbetçi eczane arıyorum.<br>**assistant:** Hangi il ve ilçedesin?<br>**user:** Ankara, Çankaya. | acik_eczane {"il": ["Ankara"], "ilce": ["Çankaya"]} | sehir_hava_tahmini_bak, acik_eczane, yol_suresi, muayene_randevusu |
| f04-supplied | **user:** Kerem'e para yolla.<br>**assistant:** Ne kadar göndereyim?<br>**user:** Bin iki yüz lira. | kayitli_kisiye_havale {"alici": ["Kerem"], "tutar": [1200]} | fatura_kes, doviz_hesapla, mesaj_ilet, kayitli_kisiye_havale |
| f05-supplied | **user:** Çalışma odasının klimasını ayarlar mısın?<br>**assistant:** Kaç derece olsun?<br>**user:** 20 yap. Yok, 21 olsun. | klima_derecesi {"oda": ["çalışma odası"], "derece": [21]} | lamba_parlakligi, alarm_ekle, geri_sayim_baslat, klima_derecesi |
| f06-supplied | **user:** Pazar günü Isparta'ya otobüs lazım.<br>**assistant:** Nereden bineceksin?<br>**user:** Denizli'den. | otobus_sefer_listesi {"kalkis": ["Denizli"], "varis": ["Isparta"], "tarih": ["2026-10-18"]} | otobus_sefer_listesi, ucus_bilgisi, arac_kirala, yol_suresi |
| f07-supplied | **user:** 50.000 TL kredi için taksit hesapla, 18 ay.<br>**assistant:** Aylık faiz oranı nedir?<br>**user:** Yüzde 3 diyorlar. | kredi_taksidi {"tutar": [50000], "vade_ay": [18], "aylik_faiz": [3]} | doviz_hesapla, fatura_borcu, kredi_taksidi, kayitli_kisiye_havale |
| f08-supplied | **user:** Vücut kitle indeksimi hesaplar mısın?<br>**assistant:** Boyunu ve kilonu yazar mısın?<br>**user:** 1.82, 90 kilo. | vki_hesapla {"kilo_kg": [90], "boy_cm": [182]} | kargo_fiyati, vki_hesapla, yakit_gideri, muayene_randevusu |
| f01-answered | **user:** Yarın Artvin'de hava nasıl?<br>**assistant:** [{"name": "sehir_hava_tahmini_bak", "arguments": {"sehir": "Artvin", "tarih": "2026-10-15"}}]<br>**tool:** {"durum": "sağanak yağışlı", "en_yuksek": 14, "en_dusuk": 8} | çağrı yok, şunlardan biri geçmeli: yağış, yağmur, sağanak | yol_suresi, bos_oda_listele, sehir_hava_tahmini_bak |
| f02-answered | **user:** TR-55012 numaralı siparişim nerede?<br>**assistant:** [{"name": "siparis_nerede", "arguments": {"siparis_no": "TR-55012"}}]<br>**tool:** {"durum": "dağıtımda", "sube": "Manisa", "tahmini_teslim": "2026-10-14"} | çağrı yok, şunlardan biri geçmeli: dağıtım, bugün, manisa | kargo_fiyati, iade_talebi_ac, siparis_nerede |
| f03-answered | **user:** PC3071 bugün rötarlı mı?<br>**assistant:** [{"name": "ucus_bilgisi", "arguments": {"ucus_kodu": "PC3071", "tarih": "2026-10-14"}}]<br>**tool:** {"rotar_dk": 45, "yeni_kalkis": "17:25"} | çağrı yok, şunlardan biri geçmeli: 45, 17:25, 17.25 | ucus_bilgisi, arac_kirala, otobus_sefer_listesi |
| f04-answered | **user:** Defne'ye 600 lira gönder.<br>**assistant:** [{"name": "kayitli_kisiye_havale", "arguments": {"alici": "Defne", "tutar": 600}}]<br>**tool:** {"basarili": false, "hata": "yetersiz bakiye"} | çağrı yok, şunlardan biri geçmeli: yetersiz, bakiye, yeterli | kayitli_kisiye_havale, mesaj_ilet, fatura_borcu |
| f05-answered | **user:** Bu akşam Nar Ocakbaşı'nda 19.00'a iki kişilik masa ayırt.<br>**assistant:** [{"name": "restoranda_yer_ayir", "arguments": {"restoran": "Nar Ocakbaşı", "tarih": "2026-10-14", "saat": "19:00", "kisi_sayisi": 2}}]<br>**tool:** {"basarili": false, "bos_saatler": ["18:00", "21:00"]} | çağrı yok, şunlardan biri geçmeli: 18:00, 18.00, 21:00, 21.00 | bos_oda_listele, takvim_kaydi_olustur, restoranda_yer_ayir |
| f06-answered | **user:** 6671204 numaralı aboneliğin elektrik borcu ne kadar?<br>**assistant:** [{"name": "fatura_borcu", "arguments": {"abone_no": "6671204", "tur": "elektrik"}}]<br>**tool:** {"borc_tl": 0, "son_odeme": null} | çağrı yok, şunlardan biri geçmeli: borç yok, borcu yok, borcunuz yok, borcun yok, 0 tl, 0 lira, bulunmuyor, bulunmamakta, borcu bulunma, ödenmemiş fatura | fatura_kes, abonelik_iptali, fatura_borcu |
| f07-answered | **user:** GS-72 kodlu gömlek Adana mağazasında var mı?<br>**assistant:** [{"name": "magaza_stogu", "arguments": {"urun_kodu": "GS-72", "sehir": "Adana"}}]<br>**tool:** {"stok": 3, "bedenler": ["M", "XL"]} | çağrı yok, şunlardan biri geçmeli: 3, üç, xl | siparis_nerede, iade_talebi_ac, magaza_stogu |
