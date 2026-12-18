# AFLA: Kuru incirde aflatoksin şüphesinin UV floresansla uçta tespiti

365 nm UV ışık altında sarı filtrenin arkasından çekilen her kuru incir görüntüsünü T3 Gemstone O1
üzerinde, tamamı TIDL hızlandırıcısında çalışan bir MobileNetV2 ile "temiz" ya da "şüpheli" olarak
sınıflandıran, internetsiz çalışan ön ayıklama sistemi.

## Problem ve kullanım senaryosu

Aflatoksin, *Aspergillus* küflerinin ürettiği, kanserojen bir toksindir ve kuru incir ihracatında
en sık ret nedenlerinden biridir. Aflatoksinli incirlerin bir kısmı 365 nm UV ışık altında parlak
yeşilimsi-sarı (BGY, *bright greenish-yellow*) floresans verir. Bugün işletmelerde bu ön ayıklama
karanlık odalarda, işçilerin UV lamba altında incirleri tek tek elle seçmesiyle yapılır: işçi UV
ışığa maruz kalır, yorgunlukla dikkat düşer ve karar kişiden kişiye değişir.

AFLA bu işi kapalı bir kabinde yapar: incir tablaya gelir, UV altında görüntülenir, model kararı
verir ve incir "temiz" ya da "şüpheli" kutusuna ayrılır. AFLA laboratuvar analizinin yerini almaz;
elle yapılan UV ön ayıklamasını otomatikleştirir ve şüpheli incirleri analize yönlendirir.

**Neden uçta (kart üzerinde):**

- **Gecikme:** Karar her incir için tabla dönmeden verilmeli. Buluta gidip gelmek ağ gecikmesi ve
  kesinti riski ekler; kartta tek görüntünün çıkarımı milisaniyeler sürer.
- **Bağlantı:** Ayıklama kabinleri depo ve tarla yakınındaki tesislerde çalışır, internet güvenilir
  değildir. Kurulumdan sonra sistem hiçbir dış kaynağa ihtiyaç duymaz.
- **Maliyet ve ölçek:** Kabin başına bir O1 kartı, sunucu ya da abonelik gerektirmez; küçük
  üreticiler de kullanabilir.
- **Veri:** Üreticinin parti görüntüleri tesisten çıkmaz.

## Donanım düzeneği

| Parça | Model | Bağlantı |
|---|---|---|
| Kart | T3 Gemstone O1 (TI AM67A / J722S, C7x DSP + MMA hızlandırıcı) | — |
| Kamera | G-TEK X52 720p USB webcam (UVC) | USB 2.0, O1'in USB-A girişi |
| UV ışık | 365 nm UV-A el feneri | kabine sabit, pil |
| Optik filtre | Sarı polikarbon cam (UV'yi keser, BGY floresansını geçirir) | kamera önü |
| Kabin ve tabla | 3D baskı (PETG), iç yüzey mat siyah | — |

![Düzenek](docs/duzenek.jpg)

**Uzaktan erişim ve simüle kamera:** Takımın fiziksel bir O1'i yok; geliştirme ve ölçüm T3'ün
uzaktan erişim kartlarında yapıldı. Bu kartlara takıma özel çevre birimi bağlanamadığı için kamera
görüntüleri düzenekte kaydedilip karta dosya olarak verildi. T3 Gemstone ekibinin 14.12.2026'da
forumda verdiği yanıta göre, fiziksel müdahale gerektiren sensör ya da kamera verisi simüle
edilebilir ve bunun belirtilmesi yeterlidir. Uygulama gerçek kamerayla da aynı kodla çalışır
(`src/demo.py --kaynak 0`).

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum (requirements.txt, apt.txt, varsa model dosyalarının indirilmesi ve kurulum.sh)
# Ek paket yok: numpy, OpenCV ve TIDL destekli onnxruntime referans ortamda hazır gelir.
# Model (ONNX) ve TIDL için derlenmiş dosyalar repoda, model/ altındadır; indirme gerekmez.
sudo bash takimlar/afla/src/kart_kontrol.sh     # ortamı ve TIDLExecutionProvider'ı doğrular

# Uygulamayı çalıştırma
cd takimlar/afla && sudo su
source /opt/t3-edgeai-env
python3 src/demo.py --kaynak 0 --pencere                       # USB kamera (/dev/video0)
python3 src/demo.py --kaynak demo/incirler.mp4 --http 8080      # kayıtlı video, tarayıcıda izle

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim afla
```

`degerlendir.sh` önce modeli TIDL hızlandırıcısıyla, sonra aynı test setini yalnız CPU ile
çalıştırır; ikisinin hızını ve tahmin uyumunu `sonuc.json`'daki `ek_metrikler`'e yazar. Görüntü
başına tahminler `tahminler.csv`'dedir.

## Model

- **Mimari:** MobileNetV2 (torchvision), son katmanı 2 sınıfa değiştirilip tüm ağ ince ayarlandı. Girdi 320×240 RGB (kameranın 4:3 oranı; floresan lekeleri küçük olduğu için 224×224'ten büyük seçildi). Çıkışta Softmax modelin içindedir.
- **Model biçimi:** ONNX (opset 11, sabit 1×3×240×320 girdi) + TIDL artifacts: `model/artifacts/` 16 bit (varsayılan), `model/artifacts_8bit/` 8 bit (hız karşılaştırması için).
- **Model dosyaları:** [`model/afla_mnv2.onnx`](model/afla_mnv2.onnx) (8,9 MB), [`model/artifacts/`](model/artifacts), [`model/model_bilgi.json`](model/model_bilgi.json) (sınıflar, normalizasyon, eşik, eğitim geçmişi), [`model/tidl_derleme.json`](model/tidl_derleme.json) ve [`model/tidl_derleme_8bit.json`](model/tidl_derleme_8bit.json) (derleme özeti, nicemleme kaybı).
- **Görev türü:** İkili görüntü sınıflandırma: `temiz` (0), `supheli` (1). "Şüpheli" = görüntüde BGY floresansı görünüyor.
- **Başarım metriği ve gerekçesi:** **F2 skoru (pozitif sınıf: şüpheli).** İki hata türünün bedeli eşit değildir: kaçırılan bir aflatoksinli incir (yanlış negatif) tüketiciye ve ihracat partisine ulaşır ve partinin tamamının reddine yol açabilir; yanlışlıkla şüpheli ayrılan temiz bir incir (yanlış pozitif) yalnızca ikinci kontrole gider. F2, duyarlılığa (yakalama oranı) kesinlikten 4 kat fazla ağırlık verir ama her inciri "şüpheli" demeyi de cezalandırır; düz doğruluk ise sınıflar dengesiz olduğunda (çoğu incir temizdir) yanıltıcıdır. Karar eşiği doğrulama kümesinde F2'yi en yükseltecek şekilde seçilir. Ek olarak duyarlılık, yanlış ret oranı, kesinlik, F1, dengeli doğruluk ve ROC AUC raporlanır.
- **Eğitim verisi:** Eğitim 924, doğrulama 192 görüntü (şu anki model yalnızca sentetik veriyle eğitildi; gerçek veri eklenince bu satır güncellenecek).
  - *Sentetik:* AFLA projesinin fiziksel tabanlı incir oluşturucusu (`sim/tools/synth_dataset.py`, [AFLA reposu](https://github.com/AzraDeveli/AFLA/tree/simulation-synth-dataset)) ile üretilen 220 farklı incirin 6'şar görüntüsü (1.320 görüntü; incir başına %70 eğitim, %15 doğrulama, %15 test). Oluşturucu kabin geometrisini, 365 nm LED'in görünür mor kuyruğunu, sarı filtrenin kanal geçirgenliğini, incir kabuğunun kendi zayıf floresansını, BGY lekelerinin (zayıf / orta / güçlü) ve UV'de parlamayan şeker kabuklarının (zor negatif) görünümünü modeller. Etiket görüntü başınadır: lekenin bu görüntüde görünüp görünmediğini oluşturucu bilir. Görüntülerin %30'u şüphelidir. Örnekler: [`docs/sentetik_ornekler.jpg`](docs/sentetik_ornekler.jpg).
  - *Gerçek:* AFLA düzeneğinde, test setiyle aynı kamera, mesafe, UV fener ve filtreyle çekilen videolardan alınan kareler (`training/hazirla_gercek.py`).
  - Lisans: takımın kendi verisi; paylaşılmamıştır.
- **Test verisi:** `test-seti/` T3 sınıflandırma biçimindedir (`siniflar.txt`, `goruntuler/temiz`, `goruntuler/supheli`). Ayrım **incir başınadır**: bir incirin bütün görüntüleri tek bir kümeye düşer, test setindeki incirleri model eğitimde hiç görmemiştir. Dosya adı verinin kaynağını söyler (`gercek_...` / `sentetik_...`) ve `degerlendir.sh` metrikleri iki alt küme için ayrıca da yazar. Şu anki test seti: 204 görüntü (137 temiz, 67 şüpheli), 34 farklı incir, tamamı sentetik; gerçek incirler eklenecek.
- **Eğitim süreci:** x86_64 CPU (4 çekirdek), PyTorch 2.x, ImageNet ön eğitimli ağırlıklarla başlayıp 10 epoch tam ince ayar; AdamW, OneCycle öğrenme hızı (en çok 5e-4), sınıf ağırlıklı çapraz entropi, etiket yumuşatma 0,05. Veri artırma: yatay/dikey çevirme, ±20° döndürme, öteleme ve ölçek, parlaklık/kontrast/doygunluk oynaması (UV fener gücü ve pozlama farkları için), hafif bulanıklık. Her epoch sonunda doğrulama F2'si hesaplanır, en iyi epoch saklanır. Betikler: [`training/`](training).
- **Hızlandırıcıya derleme:** TI edgeai-tidl-tools **11_00_06_00** (AM67A, Processor SDK 11.0 ile uyumlu), ONNX Runtime `TIDLCompilationProvider`, x86_64 Ubuntu üzerinde. Eğitim kümesinden 40 kalibrasyon görüntüsü, `accuracy_level=1`, 5 kalibrasyon yinelemesi. Derleme ardından x86 üzerindeki TIDL öykünmesiyle nicemlenmiş ağ float ağla test setinde karşılaştırıldı: **8 bit** nicemleme sınıflamayı (ROC AUC 1,00) korudu ama olasılıkları kaydırdı ve eşikteki kararların %47'sini değiştirdi (F2 0,985 → 0,770); **16 bit** float modelle kararların %99,5'inde aynı (F2 0,982, olasılık farkı ort. 0,0035). Jüri değerlendirmesinde doğruluk ana ölçüt olduğu için **16 bit varsayılan** seçildi; 8 bit derleme hız karşılaştırması için pakette (`--artifacts artifacts_8bit`). Betik: [`training/tidl_derle.py`](training/tidl_derle.py).
- **Hızlandırıcıda / CPU'da çalışan kısım:** Ağın **tamamı** C7x DSP + MMA üzerinde, tek bir TIDL alt grafında çalışır: ONNX Runtime grafındaki 101 düğümün 101'i (Conv, derinlemesine ayrık Conv, Clip/ReLU6, Add, GlobalAveragePool, Flatten, Gemm, Softmax); alt grafın girişi modelin girişi (`girdi`), çıkışı modelin çıkışıdır (`olasilik`). CPU'da (Cortex-A53) yalnızca görüntünün okunması, 4:3 kırpma ve 320×240'a küçültme, normalizasyon (OpenCV/numpy) ve eşikle karar kalır.
- **Hazır model kullanıldıysa:** Başlangıç ağırlıkları torchvision MobileNetV2 ImageNet-1K (`IMAGENET1K_V1`, BSD-3-Clause). Model takım verisiyle ince ayarlanmıştır; sınıflandırma katmanı sıfırdan eğitilmiştir.

## Sonuçlar

[doldurulacak: `sudo python3 olcum/calistir.py --takim afla` çıktısı, uzak O1 kartında]

| | Değer |
|---|---|
| F2 (şüpheli) | |
| FPS | |
| Gecikme ortalama / p95 (ms) | |

Kart öncesi doğrulama (x86 üzerinde TIDL öykünmesi, aynı `degerlendir.sh`, 204 sentetik test görüntüsü):
16 bit TIDL ile F2 0,982, duyarlılık 1,00 (67 şüphelinin 67'si yakalandı), yanlış ret oranı %4,4
(137 temizden 6'sı), ROC AUC 1,00; float CPU modeliyle kararların %99,5'i aynı. Öykünmedeki süreler
kartı temsil etmez; FPS ve gecikme kartta ölçülecek.

## Demo videosu

[doldurulacak: YouTube bağlantısı]

Video uzak masaüstünde, O1 üzerinde çalışan `src/demo.py`'nin kesintisiz ekran kaydıdır. Girdi,
AFLA düzeneğinde çekilmiş ve eğitimde **kullanılmamış** incirlerin UV videosudur; kare üstünde
"SIMULE KAMERA" yazısı, sınıf, şüpheli olasılığı, çıkarım süresi ve FPS görünür. Videonun başında
`kart_kontrol.sh` çıktısı (kart modeli, TIDLExecutionProvider) gösterilir.

## Bu yarışmadaki katkı

AFLA, Arduino UNO Q ile geliştirilen bir ön ayıklama ünitesi olarak başladı
([AFLA reposu](https://github.com/AzraDeveli/AFLA), Robotistan Arduino UNO Q yarışması). Bu yarışma
öncesinde var olanlar: UNO Q'nun mikrodenetleyici yazılımı (bant, LED strobe, tabla), Linux tarafında
klasik görüntü işleme dedektörü ve henüz eğitilmemiş bir YOLO modeli için yer, Gazebo simülasyonu ve
sentetik incir oluşturucusu.

Bu yarışma süresinde yapılanlar:

- Görevin, T3 test seti biçimine ve jüri ölçümüne uygun **görüntü sınıflandırmaya** dönüştürülmesi ve metriğin (F2) seçilmesi,
- **Modelin eğitilmesi:** MobileNetV2 ince ayarı, eşik seçimi, ONNX'e aktarma (UNO Q sürümünde eğitilmiş model yoktu),
- **TIDL'e uyarlama:** edgeai-tidl-tools ile 8 bit derleme, ağın tamamının hızlandırıcıda çalıştığının doğrulanması, nicemleme kaybının ölçülmesi, TIDL/CPU karşılaştırması,
- O1 için değerlendirme betiği, canlı demo uygulaması ve kart kontrol betiği,
- Gerçek verinin toplanması ve incir başına ayrılmış test seti.

## Kullanılan yapay zekâ araçları

- **Claude (Anthropic, Claude Code):** `src/` ve `training/` altındaki kodun ve TIDL derleme akışının yazılması, kuralların ve TI dokümantasyonunun incelenmesi, bu README'nin taslağı. Çıktılar takım tarafından okunup kartta denendi.

## Takım ve lisans

- **Takım:** AFLA
- **Takım Kaptanı:** azradeveli
- **Üyeler:** alihaydarsucu, msake592
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:** torchvision MobileNetV2 ImageNet-1K ağırlıkları (BSD-3-Clause), PyTorch (BSD-3-Clause), ONNX / ONNX Runtime (Apache-2.0 / MIT), TI edgeai-tidl-tools ve TIDL (TI lisansı, BSD-3-Clause), OpenCV (Apache-2.0), NumPy (BSD-3-Clause). Sentetik veri AFLA reposundaki takımın kendi oluşturucusuyla üretildi (MIT).
