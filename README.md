# Türkçe AdaptiveFreqMorph Tokenizer

Python ve Rust uygulamaları, AFM v8 notebook’unun TTC4900 deneyinde seçilen yapılandırmayı kullanır. Eğitimli model `models/afm.model` iki dilde de açılabilir. Örneğin **değerlendirmelerinizden**, `▁değerlen · dir · mel · er · in · iz · den` olarak kodlanır. `▁` sözcük başındaki boşluk işaretidir.

Eğitilmiş sözlükteki parçalar ve puanları [afm.vocab](models/afm.vocab) dosyasında bulunur. Beş Rust koşusunun tezle karşılaştırması, tokenizer hız ölçümü ve test ayrıntıları [deney raporunda](results/README.md) yer alır.

## Kullanım

Bu bilgisayarda derlenmiş Rust programı doğrudan çalışır.

```sh
./target/release/afm-tokenizer tokenize models/afm.model 'değerlendirmelerinizden'
```

Kaynak koddan çalıştırmak için güncel bir Rust araç zinciri yeterlidir.

```sh
cargo run --locked --release --bin afm-tokenizer -- tokenize models/afm.model 'değerlendirmelerinizden'
```

Python sürümü `sentencepiece==0.2.2` kullanır.

```python
from afm import AdaptiveFreqMorphTokenizer

tok = AdaptiveFreqMorphTokenizer("models/afm.model")
print(tok.tokenize("küreselleşebileceklerimizden"))
ids = tok.encode("Ankara ve İstanbul")
print(tok.decode(ids))
```

Kendi derleminizden Python modeli eğitmek için `AdaptiveFreqMorphTokenizer.train(metinler, "model_dizini")` çağrısını kullanabilirsiniz. `metinler` her elemanı bir belge olan bir dizidir. Küçük derlemler için `Config(vocab_size=...)` ile öğrenilebilecek bir sözlük boyutu seçilir. Rust kütüphanesinin karşılığı `Tokenizer::train` çağrısıdır. Kaydedilmiş bir AFM modelini açmak için ek listesine veya eğitim metinlerine ihtiyaç yoktur.

## Algoritma

1. Eğitim metinlerindeki kontrol karakterleri temizlenir. Notebook’un Unicode sözcük sınırları ve küçük harfe dönüştürme davranışı izlenir. En sık 500 sözcük arasından en az 75 kez geçenler korunur. Eşit frekansta ilk karşılaşılan sözcük önceliklidir.
2. Sözcüklerin kenarındaki noktalama ayrılır. Sık sözcükler, üç karakterden kısa gövdeler ve rakam içeren gövdeler olduğu gibi kalır. Diğer gövdeler küçük harfe çevrilir. Sağdan başlayarak en uzun ek seçilir. En az üç karakterlik kök bırakılır ve en çok dört ek çıkarılır.
3. En az dört karakterlik köklerde ardışık ünlüler arasındaki ünsüz sayısına göre hece sınırları bulunur. Sonraki hece beş karakterden kısaysa veya ek listesinde yer alıyorsa en çok üç hece birleştirilir. Ekler özgün sırasıyla sona eklenir.
4. Morfolojik parçalar boşlukla ayrılarak SentencePiece BPE eğitilir. Sözlük boyutu 16.000, karakter kapsaması 0,995 ve özel kimlikler PAD=0, UNK=1, BOS=2, EOS=3’tür. Bayt geri dönüşü kapalıdır. 258 ekin sabitlenmiş listesi, notebook’un yerleşik eklerini ve dış sözlüğü içerir. [Özgün ek sözlüğü](https://github.com/malibayram/Tokens_with_Meaning_A_Hybrid_Tokenization_Approach_for_NLP/blob/main/turkish-mft-tokenizer/vocabs/ekler.json)
5. Çıkarımda temizlenmiş **özgün metin** doğrudan BPE’ye verilir. Morfolojik ön işleme eğitim derlemine özgüdür. Bu nedenle koruma listesi bir sözcüğün çıkarımda daima tek token olacağını garanti etmez. `decode` varsayılan olarak UNK dahil özel kimlikleri atlar. Bu davranış v8 ile uyumludur.

Python, SentencePiece’in resmî bağlayıcısını kullanır. Rust eğitim derlemini oluşturur, aynı BPE eğitmenini `spm_train` üzerinden çağırır ve model dosyasını Rust’ta okur. AFM BPE kodlayıcısı normalleştirilmiş UTF-8 metinde bitişik adayları model puanına göre bir öncelik kuyruğunda birleştirir. Normalleştirme ve kod çözme için `sentencepiece-rs` kullanılır. Sınıflandırma eğitimi, erken durdurma ve test, Rust’taki `classify` programında LibTorch ile çalışır.

## TTC4900 deneyini tekrarlama

**Bağımlılıklar.** Tokenizer eğitimi için `spm_train --version` çıktısı 0.2.2 olmalıdır. Projenin Python bağımlılıkları `requirements.txt` içindedir. Rust sınıflandırıcısı için `tch 0.20` ile uyumlu LibTorch 2.7.0 gerekir. Aşağıdaki örnek, macOS üzerinde Python 3.13 sanal ortamındaki PyTorch kitaplıklarını kullanır. Linux’ta dinamik kitaplık yolu için `LD_LIBRARY_PATH`, çalıştırma aygıtı için `cuda` veya `cpu` seçilebilir. [SentencePiece derleme talimatı](https://github.com/google/sentencepiece/tree/v0.2.2) · [tch ve LibTorch](https://github.com/LaurentMazare/tch-rs/tree/v0.20.0)

```sh
python -m pip install -r requirements.txt torch==2.7.0
export LIBTORCH="$(python -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent)')"
export DYLD_LIBRARY_PATH="$LIBTORCH/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
# Apple Clang ile LibTorch 2.7 başlıkları için
export CXXFLAGS="-Wno-invalid-specialization"
cargo build --release --locked --features classifier
```

**Veri.** Aşağıdaki parquet dosyasının SHA-256 özeti, özgün önbellekteki kopyayla doğrulandı. Bölme işlemi `category` alanına göre tabakalıdır. Önce %30 ayrılır, bu bölüm iki eşit parçaya bölünür. Her iki çağrıda da scikit-learn ve `random_state=42` kullanılır. Belgelerin sırası frekans eşitliklerini ve metrik örneklemini etkiler. [Sabitlenmiş TTC4900 verisi](https://huggingface.co/datasets/savasy/ttc4900/blob/236e17b0c497ceb5437c175cb1ffaae201bfb287/ttc4900/train-00000-of-00001.parquet)

```sh
mkdir -p .work/reproduction/results
curl -fL 'https://huggingface.co/datasets/savasy/ttc4900/resolve/236e17b0c497ceb5437c175cb1ffaae201bfb287/ttc4900/train-00000-of-00001.parquet' -o .work/ttc4900.parquet
work=.work/reproduction
python experiment/prepare.py .work/ttc4900.parquet "$work/data" > "$work/results/split.json"
target/release/afm-tokenizer train "$work/data/train.jsonl" "$work/rust"
for part in train val test; do
    target/release/afm-tokenizer export "$work/rust/afm.model" "$work/data/$part.jsonl" "$work/$part.ids" > "$work/results/$part-tokenizer.json"
done
PYTHONPATH=. python experiment/check_parity.py "$work" > "$work/results/parity.json"
experiment/repeat.sh "$work" "$work/results" mps
python experiment/compare.py "$work/results" "$work/data/test.jsonl" > "$work/results/comparison.json"
```

**Protokol.** Rust tokenizer yalnızca 3.430 eğitim belgesinden öğrenir. Eğitim metrikleri v8’deki gibi ilk 3.000 eğitim belgesinde, BOS/EOS eklenmeden ve uzunluk kısıtlanmadan hesaplanır. Fertility toplam token / boşlukla ayrılmış sözcük, compression özgün Unicode karakteri / token, UNK oranı bilinmeyen kimlik / token olarak tanımlanır. SentencePiece’in varsayılan 4.192 bayt sınırı, eğitim için hazırlanmış 487 uzun satırı elemiştir. BPE eğitmeni böylece 2.943 satır kullanmıştır. Sınıflandırıcı tüm 3.430 eğitim belgesini kullanır.

Sınıflandırıcı 256 boyutlu embedding, iki katmanlı çift yönlü LSTM (yön başına 128), sekiz başlı dikkat, artık bağlantı, katman normalleştirme ve maskeli ortalama içerir. Yedi çıkışlı ağın dropout oranı 0,35’tir. BOS/EOS eklenir, ardından ilk 512 kimlik alınır ve sağdan doldurulur. Eğitimde batch boyutu 16, üst sınır 15 epoch, gradyan norm sınırı 1,0’dır. Ters frekansla yerine koymalı örnekleme, sınıf ağırlıklı focal loss (γ=2), AdamW (ağırlık çürümesi 0,3) ve kosinüs OneCycle (tepe öğrenme oranı 0,0005) kullanılır. 735 doğrulama belgesindeki kayıp en az 0,005 düzeyinde iyileşmezse dört epoch sonra durulur. Ayrı 735 belge test içindir.

Notebook’un en iyi ağırlıkları tutan `state_dict().copy()` çağrısı tensör depolamasını paylaşır. Bu nedenle tarihsel karşılaştırmanın ana sonucu durma epoch’undaki testtir. Rust ayrıca en iyi doğrulama durumunun bağımsız kopyasını saklar ve iki sonucu birlikte yazar. Aynı tohumla beş tekrar, başlangıç tohumu değişimine duyarlılığı ölçmez.

`repeat.sh` her koşunun durma ve en iyi doğrulama ağırlıklarını çalışma dizininde saklar. Aşağıdaki komutlar ilk koşunun Rust tahminlerini Python’daki BiLSTM ve `nn.MultiheadAttention` katmanlarıyla yeniden hesaplar, ardından tokenizer kodlama hızını ölçer. Hız ölçümünde bir ısınma geçişinden sonra 735 belge beş kez kodlanır. Süre yalnızca bellekteki metinlerin token kimliklerine dönüşümünü kapsar.

```sh
python experiment/check_classifier.py "$work/test.ids" "$work/results/run-1" "$work/checkpoints/1"
PYTHONPATH=. python experiment/speed.py "$work/rust/afm.model" "$work/data/test.jsonl"
```

Metal değerlendirmesinde LSTM dropout oranı açıkça sıfırlanır. LibTorch 2.7’nin MPS önbellek anahtarı dropout oranını içerir, eğitim bayrağını içermez. Bu ayrım aynı boyuttaki doğrulama grubunun eğitim grafiğini yeniden kullanmasını önler. Bu davranış için CPU ile karşılaştırmalı bir GPU testi de vardır. [PyTorch 2.7 MPS LSTM uygulaması](https://github.com/pytorch/pytorch/blob/v2.7.0/aten/src/ATen/native/mps/operations/RnnOps.mm#L134-L137)

```sh
cargo test --release --locked
cargo test --release --locked --features classifier --bin classify -- --ignored
```
