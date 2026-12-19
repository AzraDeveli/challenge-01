#!/usr/bin/env python3
"""AFLA canlı demo: kameradan ya da önceden kaydedilmiş bir videodan gelen her kareyi O1 üzerinde
sınıflandırır ve sonucu, olasılığı, FPS'i ve gecikmeyi karenin üzerine çizer.

Uzaktan erişimli kartlara takım çevre birimi takılamadığı için demo videosunda kamera yerine,
AFLA düzeneğinde (USB kamera + 365 nm UV + sarı filtre) önceden çekilmiş ve eğitimde
KULLANILMAMIŞ bir video okunur. Bu, karenin üstünde "SIMULE KAMERA" yazısıyla belirtilir
(T3 yetkilisinin uzaktan erişim için verdiği yanıta göre).

Örnekler (kart üzerinde, root ve `source /opt/t3-edgeai-env` sonrası):
    python3 src/demo.py --kaynak demo/incirler.mp4 --pencere            # uzak masaüstünde pencere
    python3 src/demo.py --kaynak demo/incirler.mp4 --http 8080          # tarayıcıda http://localhost:8080
    python3 src/demo.py --kaynak demo/incirler.mp4 --kayit cikti.mp4    # işlenmiş videoyu dosyaya yaz
    python3 src/demo.py --kaynak 0 --pencere                            # gerçek USB kamera (/dev/video0)
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from afla_t3.siniflandirici import TIDL, Siniflandirici  # noqa: E402

YESIL, KIRMIZI, BEYAZ, SARI = (60, 200, 60), (40, 40, 230), (255, 255, 255), (0, 215, 255)
YAZI = cv2.FONT_HERSHEY_SIMPLEX


class SonKare:
    """HTTP akışı için son işlenmiş kareyi tutar."""

    def __init__(self) -> None:
        self.kilit, self.jpeg = threading.Lock(), None

    def koy(self, bgr: np.ndarray) -> None:
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            with self.kilit:
                self.jpeg = buf.tobytes()

    def al(self):
        with self.kilit:
            return self.jpeg


def http_baslat(port: int, son: SonKare) -> None:
    class Isleyici(BaseHTTPRequestHandler):
        def log_message(self, *a):  # sessiz
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
            self.end_headers()
            try:
                while True:
                    jpeg = son.al()
                    if jpeg:
                        self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
                    time.sleep(0.03)
            except (BrokenPipeError, ConnectionResetError):
                pass

    sunucu = ThreadingHTTPServer(("0.0.0.0", port), Isleyici)
    threading.Thread(target=sunucu.serve_forever, daemon=True).start()
    print(f"Akış: http://localhost:{port}")


def ciz(kare: np.ndarray, t, saglayici: str, fps: float, simule: bool, esik: float) -> np.ndarray:
    h, w = kare.shape[:2]
    olcek = max(w / 960, 0.6)
    cikti = kare.copy()
    ust = int(48 * olcek)
    cv2.rectangle(cikti, (0, 0), (w, ust), (20, 20, 20), -1)
    hiz = "TIDL hizlandirici (C7x+MMA)" if saglayici == TIDL else "yalniz CPU"
    cv2.putText(cikti, f"AFLA | T3 Gemstone O1 | {hiz}", (int(10 * olcek), int(32 * olcek)),
                YAZI, 0.8 * olcek, BEYAZ, 2, cv2.LINE_AA)
    sag = f"FPS {fps:5.1f}  model {t.cikarim_ms:5.1f} ms"
    (tw, _), _ = cv2.getTextSize(sag, YAZI, 0.7 * olcek, 2)
    cv2.putText(cikti, sag, (w - tw - int(10 * olcek), int(32 * olcek)), YAZI, 0.7 * olcek, BEYAZ, 2, cv2.LINE_AA)

    supheli = t.sinif == "supheli"
    renk = KIRMIZI if supheli else YESIL
    etiket = ("SUPHELI" if supheli else "TEMIZ") + f"  p(supheli)={t.p_supheli:.2f}  esik={esik:.2f}"
    cv2.rectangle(cikti, (0, ust), (w, h), renk, max(4, int(6 * olcek)))
    alt = int(56 * olcek)
    cv2.rectangle(cikti, (0, h - alt), (w, h), renk, -1)
    cv2.putText(cikti, etiket, (int(12 * olcek), h - int(18 * olcek)), YAZI, 1.0 * olcek, BEYAZ, 2, cv2.LINE_AA)
    if simule:
        not_ = "SIMULE KAMERA: onceden kaydedilmis UV video (egitimde kullanilmadi) | cikarim kartta"
        cv2.putText(cikti, not_, (int(10 * olcek), ust + int(26 * olcek)), YAZI, 0.55 * olcek, SARI, 2, cv2.LINE_AA)
    return cikti


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kaynak", required=True, help="video dosyası ya da kamera numarası (ör. 0)")
    ap.add_argument("--pencere", action="store_true", help="sonucu pencerede göster (masaüstü)")
    ap.add_argument("--http", type=int, default=0, metavar="PORT", help="MJPEG akışı aç")
    ap.add_argument("--kayit", type=Path, help="işlenmiş kareleri bu videoya yaz")
    ap.add_argument("--dongu", action="store_true", help="video bitince baştan al")
    ap.add_argument("--hiz", type=float, default=1.0, help="video oynatma hızı (1 = gerçek zaman)")
    ap.add_argument("--cpu", action="store_true", help="hızlandırıcıyı kullanma")
    ap.add_argument("--artifacts", default="artifacts", help="artifacts (16 bit) ya da artifacts_8bit")
    args = ap.parse_args()

    kamera = args.kaynak.isdigit()
    cap = cv2.VideoCapture(int(args.kaynak) if kamera else args.kaynak)
    if not cap.isOpened():
        print(f"açılamadı: {args.kaynak}", file=sys.stderr)
        return 1
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    model = Siniflandirici(hizlandirici=not args.cpu, artifacts=args.artifacts)
    model.isin()
    print(f"Çalışma yolu: {model.saglayici}")

    son = SonKare()
    if args.http:
        http_baslat(args.http, son)
    yazici = None
    sureler: deque[float] = deque(maxlen=30)
    try:
        while True:
            t_kare = time.perf_counter()
            ok, kare = cap.read()
            if not ok:
                if args.dongu and not kamera:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break
            t = model.tahmin(kare)
            sureler.append(t.toplam_ms)
            fps = 1000 / (sum(sureler) / len(sureler))
            cikti = ciz(kare, t, model.saglayici, fps, simule=not kamera, esik=model.esik)
            if args.kayit is not None:
                if yazici is None:
                    h, w = cikti.shape[:2]
                    yazici = cv2.VideoWriter(str(args.kayit), cv2.VideoWriter_fourcc(*"mp4v"), video_fps, (w, h))
                yazici.write(cikti)
            if args.http:
                son.koy(cikti)
            if args.pencere:
                cv2.imshow("AFLA - T3 Gemstone O1", cikti)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
            if not kamera:  # videoyu gerçek zamanlı oynat (model kareden hızlıysa bekle)
                bekle = (1.0 / (video_fps * args.hiz)) - (time.perf_counter() - t_kare)
                if bekle > 0:
                    time.sleep(bekle)
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if yazici is not None:
            yazici.release()
        if args.pencere:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
