# TTC4900 üzerinde Rust AFM sonuçları

Rust AFM, aynı 735 test haberi üzerinde beş eğitim koşusunda ortalama **%88,24 doğruluk** ve **%88,30 makro F1** elde etti. Tezdeki AFM değerlerine göre farklar sırasıyla **−1,28** ve **−1,21 yüzde puan**. Ayrı ayrı eğitilen Python ve Rust tokenizer’ları 4.900 belgedeki **2.435.704 token kimliğinin tamamında** eşleşti. Sayı BOS ve EOS’u hariç tutar. Eşitlik denetimi bu iki özel kimliği de kapsar. [Token eşitliği](parity.json) · [Beş koşunun özeti](comparison.json)

## Tezle karşılaştırma

Tez değerleri, “Türkçe için Frekans ve Morfolojik Kurallara Dayalı Optimize Edilmiş Tokenizasyon Yöntemi” başlıklı çalışmanın basılı 37 ve 39. sayfalarındaki Çizelge 4.1 ve 4.2’den alınmıştır. Yeni eğitilen sınıflandırıcı Rust AFM satırındadır. Diğer satırlar tarihsel sonuçları gösterir.

| Uygulama | Sözlük | Doğruluk | Makro F1 | Token/sözcük | Karakter/token | UNK |
|---|---:|---:|---:|---:|---:|---:|
| Rust AFM · beş koşu | 16.000 | %88,24 | %88,30 | 1,85 | 3,98 | %1,75 |
| Tez · AFM | 16.000 | %89,52 | %89,51 | 1,85 | 3,70 | %1,75 |
| Tez · Turkish Tokenizer | 16.300 | %88,98 | %89,07 | 1,84 | 3,98 | %0,00 |
| Tez · BERTurk | 32.000 | %87,89 | %87,92 | 1,36 | 5,41 | %0,00 |
| Tez · SP Unigram | 32.000 | %87,62 | %87,68 | 1,34 | 5,47 | %0,26 |
| Tez · SP BPE | 32.000 | %86,94 | %87,01 | 1,23 | 5,99 | %0,29 |

**Sıkıştırma farkı.** Tezin AFM satırında 3,70, v8 notebook’unun kaydedilmiş sonuç tablosunda 3,98 yer alıyor. Rust v8 formülünü izleyerek ilk 3.000 eğitim haberinde 5.959.711 Unicode karakteri ve 1.498.692 token saydı. Bu iki sayının oranı **3,9766 karakter/token**. Aynı metinlerde 811.687 sözcük ve 26.248 UNK vardı. Yuvarlanmış fertility (1,85) ve UNK oranı (0,0175) iki kaynakla da örtüşüyor. [Eğitim örneklemi sayımları](train-tokenizer.json)

Ayrı test bölümündeki 735 haber için fertility **1,8665**, compression **3,9339**, UNK oranı **%1,82**. Bu ölçümde 197.470 sözcük, 368.571 token ve 6.701 UNK sayıldı. Tez karşılaştırmasında notebook’un eğitim örneklemi kullanıldı. [Test sayımları](test-tokenizer.json)

## Beş sınıflandırma koşusu

Her koşu aynı tabakalı bölmeyi ve 42 tohumunu kullanır. Tarihsel v8 kodu model ağırlıkları için yüzeysel kopya tuttuğundan ana karşılaştırmada durma epoch’u esas alındı. Son iki sütun, doğrulama kaybında 0,005 iyileşme ölçütüyle saklanan ayrı kontrol noktasını gösterir.

| Koşu | Durma epoch’u | Doğru haber | Doğruluk | Makro F1 | Seçilen epoch | Seçilen doğruluk | Seçilen makro F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 15 | 651/735 | %88,57 | %88,65 | 13 | %88,30 | %88,41 |
| 2 | 15 | 650/735 | %88,44 | %88,55 | 12 | %88,71 | %88,71 |
| 3 | 13 | 653/735 | %88,84 | %88,89 | 9 | %87,62 | %87,64 |
| 4 | 10 | 640/735 | %87,07 | %87,08 | 6 | %85,99 | %86,08 |
| 5 | 15 | 649/735 | %88,30 | %88,34 | 14 | %88,30 | %88,36 |

Ana sonuçta doğruluğun koşular arası örnek standart sapması **0,68**, makro F1’in **0,71 yüzde puan**. Seçilen doğrulama kontrol noktalarının ortalaması **%87,78 doğruluk** ve **%87,84 makro F1**. Test bölümünde her sınıfta 105 haber bulunuyor. Bu denge, ağırlıklı ve makro F1’in eşit çıkmasını açıklıyor. Tohum ve test örnekleri beş koşuda da aynı olduğu için koşular arasındaki dağılım, farklı veri bölmelerine genelleme belirsizliğini ölçmez. [Sınıflar ve bölüm özetleri](split.json)

## Doğrulama ve süre

- Python ve Rust eğitim derlemlerinin SHA-256 özetleri eşleşti. İki sözlükteki 16.000 parçanın sırası ve puanları aynı. Notebook’a kaydedilen 15 örneğin tamamında aynı token dizileri elde edildi. Örneğin **değerlendirmelerinizden** için çıktı `▁değerlen · dir · mel · er · in · iz · den`. Bunların beşi ek listesinde yer alıyor. [Örnekler](notebook-examples.json)
- Rust’ın test örneği bazındaki tahminlerinden doğruluk, makro F1, ağırlıklı F1 ve karışıklık matrisleri scikit-learn ile yeniden hesaplandı. Beş koşudaki on ağırlık dosyası ayrıca CPU’da Python BiLSTM ve `nn.MultiheadAttention` ile değerlendirildi. Durma ağırlıklarında **3.675/3.675**, doğrulama ağırlıklarında **3.675/3.675** tahmin Rust ile aynı çıktı. Çalışan ağın 5.192.327 eğitilebilir parametresi var. [Denetim kodu](../experiment/check_classifier.py)
- Kodlama hızında tek iş parçacığıyla 735 test haberi ve aynı model kullanıldı. Isınmadan sonraki beş geçişin ortanca süresi Python için **0,254 s**, Rust için **0,223 s**. Hızlar sırasıyla **1.452.566** ve **1.656.005 token/s**. Rust/Python hız oranı **1,14×**. Ölçüm dosya okuma, model yükleme veya sınıflandırma süresini içermez. [Ham süreler](speed.json)
- Sınıflandırıcı eğitimi Rust’ta ortalama **340,2 s** sürdü. Tezdeki **147,2 s** bir NVIDIA A100 koşusuna ait. Burada Apple M3 Max, Metal ve LibTorch 2.7.0 ile FP32 kullanıldı. Tez A100 ve BF16 bildiriyor, verilen v8 eğitim hücresinde açık bir AMP çağrısı bulunmuyor. Ayrıca Rust koşusunda token kimlikleri eğitimden önce hesaplandı. Bu süreler arka uç, donanım, durma epoch’u ve veri hazırlama maliyetiyle birlikte değişir. [Çalışma ortamı](environment.json)

Her `run-N` dizininde epoch geçmişi, iki test sonucu, karışıklık matrisleri, satır bazında tahminler ve Python karşılaştırması bulunur. Çalıştırma komutları [proje kılavuzunda](../README.md) yer alır.
