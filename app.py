"""
================================================================================
📹 Phone Camera -> Python — FastRTC (WebRTC) + custom frontend
================================================================================

Mounts FastRTC's WebRTC signaling routes onto a plain FastAPI app and serves
a hand-written index.html — full CSS/JS control, no Gradio auto-UI involved.
This replaces the HF-Spaces-oriented app.py (stream.ui / @spaces.GPU / Twilio
TURN) with a version meant to run locally, exposed via Tailscale.

INSTALLATION:
    pip install fastrtc opencv-python numpy uvicorn fastapi ultralytics

RUNNING:
    Edit SOURCE for webrtc vs. ipcam, and IPCAM_URL for your phone's stream URL.
    python app.py

NETWORK SETUP (Tailscale):
    1. Install Tailscale on your PC and phone, and log in to the same account.
    2. Start Tailscale on your PC and phone.
    3. sudo tailscale up
    4. sudo tailscale serve --https 8443 localhost:8000
    5. Open https://[machine-name].ts.net:8443 on your phone(e.g., https://vdi-ubu-gpu-06.tail39a44e.ts.net:8443)

"LOCAL" SETUP (IP Camera Lite / IP Webcam):
    1. Install an IP camera app on your phone (IP Camera Lite for iOS, IP Webcam for Android)
    2. Start the app.
    3. Find the phone's tailnet IP address (e.g., 100.x.x.x) and port (usually 8080).
    4. Replace the IPCAM_URL in this file with that URL (e.g., http://100.127.152.112:8080/video).
================================================================================
"""

import os
import cv2
import threading
from pathlib import Path

from inference import Detector

# ============================================================================
# CONFIGURATION
# ============================================================================

PORT = 8000
DEFAULT_CONFIDENCE = 0.30

# "webrtc"  -> phone browser + QR code, for the actual presentation
# "ipcam"   -> pull straight from an IP Camera Lite (iOS) / IP Webcam
#              (Android) stream — no browser, no Tailscale, no QR code.
#              Fastest loop for iterating on the pipeline itself.
# "video"   -> replay an already-recorded file through the same live
#              detect-and-show loop as "ipcam" (no annotated .mp4/.csv
#              written to disk — that's PL_placas_ocr/processar_video.py's
#              job). Handy to sanity-check the real-time path against
#              known-hard footage (e.g. low-light night video) without a
#              phone/IP camera in hand.
SOURCE = os.getenv("SOURCE", "ipcam")  # "webrtc", "ipcam" or "video"
IPCAM_URL = "http://100.115.214.36:8080/video"  # replace with your phone's stream URL

# Test clips shot for this project (gitignored — large binaries, not in the
# repo). Point VIDEO_PATH at one of these, or any other local file.
_TESTS_DIR = Path(__file__).resolve().parent.parent / "PL_placas_ocr" / "tests"
VIDEO_PATH = os.getenv("VIDEO_PATH", str(_TESTS_DIR / "Placas_Noite.mp4"))

# STUN only — Tailscale puts phone and PC on the same private network, so
# this is just a fallback path, not the primary connection method.
ICE_SERVERS = {"iceServers": [{"urls": "stun:stun.l.google.com:19302"}]}

# Trained plate-detection weights (see PL_placas_ocr/train.py).
MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "PL_placas_ocr", "models", "best.pt"
)
DEVICE = os.getenv("DEVICE", "cuda")


# ============================================================================
# MODEL / HANDLER
# ============================================================================

model = Detector(MODEL_PATH).to(DEVICE)


def detection(image, conf_threshold=DEFAULT_CONFIDENCE):
    return model.detect_objects(image, conf_threshold)


# ============================================================================
# STREAM + APP (only needed for SOURCE == "webrtc" — fastrtc/fastapi are
# imported lazily here so the "ipcam" pure-Python path works without them)
# ============================================================================

app = None

if SOURCE == "webrtc":
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse
    from pydantic import BaseModel, Field
    from fastrtc import Stream

    stream = Stream(
        handler=detection,
        modality="video",
        mode="send-receive",
        rtc_configuration=ICE_SERVERS,
    )

    app = FastAPI()
    stream.mount(app)  # adds /webrtc/offer and friends

    class ConfidenceInput(BaseModel):
        webrtc_id: str
        conf_threshold: float = Field(ge=0, le=1)

    @app.post("/input_hook")
    async def input_hook(data: ConfidenceInput):
        stream.set_input(data.webrtc_id, data.conf_threshold)

    @app.get("/")
    async def index():
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")
        html = open(path).read()
        # Inject the ICE server config into the page so the client and server
        # always agree on it, instead of hardcoding it twice.
        html = html.replace("__RTC_CONFIGURATION__", str(ICE_SERVERS).replace("'", '"'))
        return HTMLResponse(content=html)


# ============================================================================
# LOCAL TEST MODE — pure Python, no browser/WebRTC at all
# ============================================================================

def run_local_capture(url, conf_threshold=DEFAULT_CONFIDENCE):
    """
    Pull frames straight from an IP camera app (IP Camera Lite / IP Webcam)
    and run them through the same `detection()` used by the WebRTC path.
    Handy for fast iteration on the pipeline itself — no Tailscale, no QR
    code, no browser permissions dance. Press 'q' to quit.
    """
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        print(f"Could not open stream: {url}")
        print("Check the IP camera app is running and the URL/IP is correct.")
        return

    latest_frame = None
    lock = threading.Lock()
    running = True

    def capture_loop():
        nonlocal latest_frame, running
        while running:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame — check connection")
                running = False
                break
            with lock:
                latest_frame = frame

    t = threading.Thread(target=capture_loop, daemon=True)
    t.start()

    cv2.namedWindow("Local Test (IP Camera)", cv2.WINDOW_NORMAL)

    print("Streaming from IP camera — press 'q' to quit")
    while running:
        with lock:
            frame = latest_frame.copy() if latest_frame is not None else None

        if frame is None:
            continue

        annotated = detection(frame, conf_threshold)
        cv2.imshow("Local Test (IP Camera)", annotated)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            running = False
            break

    cap.release()
    cv2.destroyAllWindows()


def run_video_file(path, conf_threshold=DEFAULT_CONFIDENCE):
    """
    Toca um arquivo de vídeo já gravado pelo mesmo laço "detecta e mostra"
    do modo ipcam — sem thread produtora (arquivo local não tem o problema
    de acúmulo de buffer de um stream ao vivo, lemos frame a frame direto)
    e sem salvar nada em disco. Fim do arquivo é término normal, não erro.
    """
    cap = cv2.VideoCapture(path)

    if not cap.isOpened():
        print(f"Could not open video file: {path}")
        return

    cv2.namedWindow("Local Test (Video File)", cv2.WINDOW_NORMAL)

    print("Reproduzindo arquivo local — pressione 'q' para sair")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Fim do vídeo.")
            break

        annotated = detection(frame, conf_threshold)
        cv2.imshow("Local Test (Video File)", annotated)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":

    def print_banner(lines, width=64):
        print("╔" + "═" * width + "╗")
        for line in lines:
            print("║ " + line.ljust(width - 1) + "║")
        print("╚" + "═" * width + "╝")

    if SOURCE == "ipcam":
        print_banner([
            "",
            "Local Test Mode (IP Camera, pure Python)",
            "",
            f"Source: {IPCAM_URL}",
            "Press 'q' in the video window to quit.",
            "",
        ])
        run_local_capture(IPCAM_URL, DEFAULT_CONFIDENCE)
    elif SOURCE == "video":
        print_banner([
            "",
            "Local Test Mode (Recorded Video File)",
            "",
            f"Source: {VIDEO_PATH}",
            "Press 'q' in the video window to quit early.",
            "",
        ])
        run_video_file(VIDEO_PATH, DEFAULT_CONFIDENCE)
    else:
        print_banner([
            "",
            "Phone Camera -> Python (FastRTC, custom frontend)",
            "",
            f"Local:      http://localhost:{PORT}",
            f"Tailscale:  sudo tailscale serve --https 8443 localhost:{PORT}",
            "Then generate a QR code for the https://[machine].ts.net:8443",
            "URL — that's what you scan to start the presentation demo.",
            "",
        ])
        import uvicorn
        uvicorn.run(app, host="0.0.0.0", port=PORT)
