"""AFLA incir sınıflandırıcısı.

UV (365 nm) ışık altında, sarı uzun dalga geçiren filtrenin arkasından çekilmiş tek bir incir
görüntüsünü "temiz" ya da "supheli" (aflatoksin şüphesi: parlak yeşilimsi-sarı / BGY floresans)
olarak sınıflandırır.

Çıkarım ONNX Runtime ile yapılır. Kartta TI'ın TIDLExecutionProvider'ı varsa ve model/artifacts/
klasöründe bu model için derlenmiş TIDL dosyaları bulunuyorsa model O1'in C7x DSP + MMA
hızlandırıcısında çalışır; yoksa aynı ONNX modeli CPU'da (Cortex-A53) çalışır. Hangi yolun
kullanıldığı `saglayici` özelliğinde tutulur ve sonuçlara yazılır.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MODEL_DIZINI = Path(__file__).resolve().parents[2] / "model"
TIDL = "TIDLExecutionProvider"
CPU = "CPUExecutionProvider"


def ortadan_kirp(bgr: np.ndarray, oran: float) -> np.ndarray:
    """Kareyi bozmadan modelin en-boy oranına (4:3) getirir: 16:9 kamerada yanlardan kırpar."""
    h, w = bgr.shape[:2]
    if abs(w / h - oran) < 0.01:
        return bgr
    if w / h > oran:
        yeni = int(round(h * oran))
        x0 = (w - yeni) // 2
        return bgr[:, x0:x0 + yeni]
    yeni = int(round(w / oran))
    y0 = (h - yeni) // 2
    return bgr[y0:y0 + yeni]


@dataclass
class Tahmin:
    sinif: str              # "temiz" ya da "supheli"
    p_supheli: float        # modelin "supheli" olasılığı (0..1)
    on_isleme_ms: float     # yeniden boyutlandırma + normalizasyon (CPU)
    cikarim_ms: float       # yalnızca model (TIDL ya da CPU)

    @property
    def toplam_ms(self) -> float:
        return self.on_isleme_ms + self.cikarim_ms


class Siniflandirici:
    def __init__(self, model_dizini: Path = MODEL_DIZINI, hizlandirici: bool = True,
                 log=print, artifacts: str = "artifacts") -> None:
        import onnxruntime as ort  # kartta TI'ın derlemesi (t3-onnxruntime)

        model_dizini = Path(model_dizini)
        bilgi = json.loads((model_dizini / "model_bilgi.json").read_text(encoding="utf-8"))
        self.bilgi = bilgi
        self.siniflar: list[str] = bilgi["siniflar"]
        self.supheli_no = self.siniflar.index("supheli")
        self.genislik, self.yukseklik = bilgi["girdi_boyutu"]          # W, H
        self.ortalama = np.array(bilgi["ortalama"], np.float32).reshape(3, 1, 1)
        self.std = np.array(bilgi["std"], np.float32).reshape(3, 1, 1)
        self.esik = float(bilgi["supheli_esigi"])
        onnx_yolu = str(model_dizini / bilgi["onnx"])
        # artifacts/ = 16 bit TIDL derlemesi (varsayılan), artifacts_8bit/ = karşılaştırma için 8 bit
        artifacts = model_dizini / artifacts
        self.artifacts = artifacts.name

        so = ort.SessionOptions()
        self.saglayici = CPU
        self.oturum = None
        if hizlandirici:
            mevcut = ort.get_available_providers()
            if TIDL not in mevcut:
                log(f"UYARI: {TIDL} yok (mevcut: {mevcut}); CPU kullanılacak")
            elif not (artifacts / "allowedNode.txt").is_file():
                log(f"UYARI: {artifacts} içinde TIDL dosyaları yok; CPU kullanılacak")
            else:
                secenekler = {"artifacts_folder": str(artifacts), "platform": "J7",
                              "version": "7.2", "debug_level": 0}
                try:
                    self.oturum = ort.InferenceSession(
                        onnx_yolu, providers=[TIDL, CPU], provider_options=[secenekler, {}],
                        sess_options=so)
                    self.saglayici = TIDL
                except Exception as hata:  # noqa: BLE001 - her durumda CPU'ya düşülür
                    log(f"UYARI: TIDL oturumu açılamadı, CPU kullanılacak: {hata}")
        if self.oturum is None:
            self.oturum = ort.InferenceSession(onnx_yolu, providers=[CPU], sess_options=so)
        self.girdi_adi = self.oturum.get_inputs()[0].name

    # ------------------------------------------------------------------ ön işleme
    def on_isle(self, bgr: np.ndarray) -> np.ndarray:
        """BGR uint8 kare -> 1x3xHxW float32 (RGB, ImageNet normalizasyonu)."""
        kare = ortadan_kirp(bgr, self.genislik / self.yukseklik)
        kare = cv2.resize(kare, (self.genislik, self.yukseklik), interpolation=cv2.INTER_AREA)
        kare = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
        x = kare.transpose(2, 0, 1).astype(np.float32) / 255.0
        x = (x - self.ortalama) / self.std
        return x[np.newaxis]

    # ------------------------------------------------------------------ çıkarım
    def olasiliklar(self, girdi: np.ndarray) -> np.ndarray:
        return self.oturum.run(None, {self.girdi_adi: girdi})[0][0]

    def tahmin(self, bgr: np.ndarray) -> Tahmin:
        t0 = time.perf_counter()
        girdi = self.on_isle(bgr)
        t1 = time.perf_counter()
        p = self.olasiliklar(girdi)
        t2 = time.perf_counter()
        p_supheli = float(p[self.supheli_no])
        sinif = "supheli" if p_supheli >= self.esik else "temiz"
        return Tahmin(sinif, p_supheli, (t1 - t0) * 1000, (t2 - t1) * 1000)

    def isin(self, tekrar: int = 5) -> None:
        """İlk çalıştırmalar (TIDL'in belleği hazırlaması) ölçüme girmesin."""
        sahte = np.zeros((1, 3, self.yukseklik, self.genislik), np.float32)
        for _ in range(tekrar):
            self.olasiliklar(sahte)
