"""
Wrapper de inferência em tempo real: detector de placas (YOLOv8, treinado em
PL_placas_ocr) + OCR (fast-plate-ocr), com desenho das caixas/texto no frame.

PL_placas_ocr/ não é um pacote instalado — é um projeto irmão neste mesmo
repo. Para reaproveitar `app.detector` / `app.pipeline` de lá sem duplicar
código, colocamos a raiz de PL_placas_ocr no INÍCIO do sys.path antes de
importar. Isso precisa vir antes de qualquer `import app...`, e antes de
qualquer outro código inserir Real_time/ à frente no sys.path — daí o bloco
logo abaixo dos imports padrão.
"""

import sys
import time
from pathlib import Path

import cv2

_PL_PLACAS_DIR = Path(__file__).resolve().parent.parent / "PL_placas_ocr"
if str(_PL_PLACAS_DIR) not in sys.path:
    # insert(0, ...) para garantir que o pacote `app` resolvido seja o de
    # PL_placas_ocr, e não colidir com nada do próprio Real_time.
    sys.path.insert(0, str(_PL_PLACAS_DIR))

from app.detector import PlateDetector  # noqa: E402
from app.ocr import PlateOCR  # noqa: E402
from app.pipeline import Pipeline  # noqa: E402

# Peso treinado do detector de placas (gerado por PL_placas_ocr/train.py).
DEFAULT_WEIGHTS = _PL_PLACAS_DIR / "models" / "best.pt"

# Conf. do YOLO na construção do detector: mantida baixa e fixa para sempre
# devolver candidatos suficientes; o filtro "de verdade" (o slider da UI) é
# aplicado por frame via `Pipeline.conf_minima` em `detect_objects`, sem
# precisar recarregar o modelo a cada ajuste.
CONF_DETECTOR_BASE = 0.15

COR_VALIDA = (0, 200, 0)      # verde: placa validada (formato BR reconhecido)
COR_INVALIDA = (0, 140, 255)  # laranja: detectou algo, mas não validou


def _desenhar_deteccoes(frame, deteccoes) -> None:
    """Sobrepõe caixa + texto lido de cada detecção no frame (in-place)."""
    for det in deteccoes:
        x1, y1, x2, y2 = det["bbox"]
        cor = COR_VALIDA if det["valida"] else COR_INVALIDA
        texto = det["placa_formatada"] or det["texto_bruto"] or "?"
        cv2.rectangle(frame, (x1, y1), (x2, y2), cor, 2)

        (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        y_texto = max(0, y1 - 8)
        cv2.rectangle(frame, (x1, y_texto - th - 6), (x1 + tw + 6, y_texto + 4), cor, -1)
        cv2.putText(frame, texto, (x1 + 3, y_texto - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)


class Detector:
    """
    Drop-in para o handler de vídeo do FastRTC: recebe um frame BGR e devolve
    o frame anotado com caixas de placa + texto lido.

    Usa o detector YOLOv8 treinado de PL_placas_ocr e o fast-plate-ocr (ONNX,
    CPU, ~5ms/placa) como OCR. O EasyOCR (fallback mais lento do pipeline
    offline) fica desligado por padrão aqui — tempo real prioriza latência, e
    fast-plate-ocr sozinho já cobre ~90% de exact-match no dataset avaliado.
    """

    def __init__(self, weights: str | Path = DEFAULT_WEIGHTS, device: str = "cpu",
                 usar_easyocr: bool = False):
        self.detector = PlateDetector(weights=weights, device=device, conf=CONF_DETECTOR_BASE)
        ocr = PlateOCR(gpu=(device != "cpu")) if usar_easyocr else None
        self.pipeline = Pipeline(detector=self.detector, ocr=ocr, conf_minima=CONF_DETECTOR_BASE)

    def to(self, device: str) -> "Detector":
        """Compatibilidade com o padrão `Detector(...).to(device)` do app.py."""
        if device != self.detector.device:
            self.detector.device = device
            self.detector.model.to(device)
        return self

    def detect_objects(self, image, conf_threshold: float = 0.3):
        # Slider da UI controla o limiar de confiança sem recriar o modelo.
        self.pipeline.conf_minima = conf_threshold

        start = time.perf_counter()
        deteccoes = self.pipeline.processar_array(image)
        print(f"Inference time: {(time.perf_counter() - start) * 1000:.2f} ms "
              f"({len(deteccoes)} placa(s))")

        anotado = image.copy()
        _desenhar_deteccoes(anotado, deteccoes)
        return anotado


if __name__ == "__main__":
    import tempfile

    import requests

    detector = Detector(device="cuda")

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        f.write(
            requests.get(
                "https://live.staticflickr.com/13/19041780_d6fd803de0_3k.jpg"
            ).content
        )
        f.seek(0)
        img = cv2.imread(f.name)

    combined_image = detector.detect_objects(img)

    cv2.namedWindow("Output", cv2.WINDOW_NORMAL)
    cv2.imshow("Output", combined_image)
    cv2.waitKey(0)
