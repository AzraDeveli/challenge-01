# training/

Modeli eğitmek, ONNX'e aktarmak ve O1'in hızlandırıcısı (TIDL) için derlemek için kullanılan
betikler. Eğitim kartta yapılmaz; betiklerin çalıştığı ortam aşağıda yazılıdır. Eğitim verisi bu
klasöre konmaz.

| Betik | Ne yapar | Ortam |
|---|---|---|
| `hazirla_sentetik.py` | AFLA sentetik incir üreticisinin çıktısını `veri/{train,valid,test}/{temiz,supheli}/` klasörlerine ayırır | Python 3.10+, OpenCV |
| `hazirla_gercek.py` | Düzenekte çekilen videolardan kare alır, 4:3 kırpıp 640×480 yapar, **incir başına** train/valid/test'e ayırır | Python 3.10+, OpenCV |
| `egit.py` | MobileNetV2'yi (ImageNet ön eğitimli) ince ayarlar, F2'ye göre en iyi epoch'u ve eşiği seçer, ONNX'e aktarır | x86_64, PyTorch 2.x, CPU yeterli |
| `test_seti_olustur.py` | `veri/test`'ten `test-seti/` oluşturur (en çok 500 örnek, gerçek veriye öncelik) | Python 3.10+, OpenCV |
| `tidl_derle.py` | ONNX'i TIDL ile 8 bit derler (`model/artifacts/`), x86 öykünmesiyle float modele göre doğruluk kaybını ölçer | x86_64 Ubuntu, Python 3.10, edgeai-tidl-tools 11_00_06_00 |

## Akış

```bash
# 1) Sentetik veri (AFLA reposunun simulation-synth-dataset dalında)
git clone -b simulation-synth-dataset https://github.com/AzraDeveli/AFLA.git afla-sim
python3 afla-sim/sim/tools/synth_dataset.py --figs 220 --views 6 --bottom 0 --input uv \
    --task detect --seed 11 --out /tmp/synth_uv
python3 training/hazirla_sentetik.py --kaynak /tmp/synth_uv --hedef veri

# 2) Gerçek veri: ham/ klasöründe temiz_07.mp4, supheli_03.mp4 ... (adlandırma: hazirla_gercek.py)
python3 training/hazirla_gercek.py --ham ham --hedef veri --her 6 --en-fazla 40

# 3) Eğitim ve ONNX
python3 training/egit.py --veri veri --cikti model --epoch 12

# 4) Test seti
python3 training/test_seti_olustur.py --veri veri --hedef test-seti --en-fazla 500

# 5) TIDL derlemesi (x86_64 Linux, Python 3.10)
export TIDL_TOOLS_PATH=$HOME/tidl/tools/AM67A/tidl_tools
export LD_LIBRARY_PATH=$TIDL_TOOLS_PATH
python3 training/tidl_derle.py --model model --kalibrasyon veri/train --kare 40 --dogrula test-seti/goruntuler
```

## TIDL araçlarının kurulumu (x86_64)

Referans ortam Processor SDK 11.0 (t3-gem-o1-edgeai 11.0) olduğu için TI'ın uyumluluk tablosuna göre
edgeai-tidl-tools **11_00_06_00** kullanıldı (AM67A için ek C7x yaması gerektirmeyen sürüm).

```bash
uv venv --python 3.10 ~/tidl/py310 && . ~/tidl/py310/bin/activate
uv pip install numpy==1.23.0 protobuf==3.20.3 onnx==1.14.0 opencv-python-headless==4.8.1.78
BASE=https://software-dl.ti.com/jacinto7/esd/tidl-tools/11_00_06_00
wget $BASE/OSRT_TOOLS/X86_64_LINUX/UBUNTU_22_04/onnxruntime_tidl-1.15.0-cp310-cp310-linux_x86_64.whl
uv pip install ./onnxruntime_tidl-1.15.0-cp310-cp310-linux_x86_64.whl
mkdir -p ~/tidl/tools/AM67A && cd ~/tidl/tools/AM67A
wget $BASE/TIDL_TOOLS/AM67A/tidl_tools.tar.gz && tar xzf tidl_tools.tar.gz
```

Derleme sonunda `model/tidl_derleme.json` hangi düğümlerin hızlandırıcıya gittiğini
(`tamami_hizlandiricida`) ve x86 öykünmesinde nicemlemenin doğruluğa etkisini yazar.
