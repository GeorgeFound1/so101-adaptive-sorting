import io
import json
import math
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

try:
    from PIL import Image, ImageDraw
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    import cv2
    import numpy as np
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

HAS_VIDEO_ENCODER = HAS_PIL or HAS_CV2

PORT = 8000
UI_DIR = Path(__file__).resolve().parent

state = {
    "model": "SmolVLA",
    "status": "IDLE",
    "attempt": 0,
    "max_attempts": 10,
    "success_count": 0,
    "history": [],
    "fps": 25.0,
    "elapsed_sec": 0.0,
    "message": "Стенд готов к запуску",
}
state_lock = threading.Lock()


def simulator_loop():
    """Имитирует работу реального main.py: серии попыток, смену моделей и режим записи датасета."""
    models = ["SmolVLA", "ACT"]
    model_idx = 0

    while True:
        current_model = models[model_idx % len(models)]
        history = []

        # Стартовая пауза ожидания перед серией
        with state_lock:
            state.update({
                "model": current_model,
                "status": "IDLE",
                "attempt": 0,
                "success_count": 0,
                "history": [],
                "fps": 0.0,
                "elapsed_sec": 0.0,
                "message": f"Модель {current_model} готова к серии",
            })
        time.sleep(1.5)

        # Небольшая пауза в режиме записи датасета (тест заглушки камер)
        with state_lock:
            state.update({
                "model": current_model,
                "status": "RECORDING",
                "attempt": 0,
                "success_count": 0,
                "history": [],
                "fps": 0.0,
                "elapsed_sec": 0.0,
                "message": "Камеры освобождены для lerobot-record",
            })
        time.sleep(3.5)

        # Серия из 5 тестовых попыток (из 10) для быстрой проверки UI
        for attempt in range(1, 6):
            start_t = time.time()
            phases = [
                "Поиск чайного пакетика...",
                "Захват пакетика клешнёй...",
                "Перенос к кружке...",
                "Опускание в кружку...",
            ]
            for step in range(20):
                elapsed = time.time() - start_t
                with state_lock:
                    state.update({
                        "model": current_model,
                        "status": "RUNNING",
                        "attempt": attempt,
                        "success_count": history.count("success"),
                        "history": list(history),
                        "fps": round(24.5 + random.uniform(-1.5, 1.8), 1),
                        "elapsed_sec": round(elapsed, 1),
                        "message": phases[min(step // 5, len(phases) - 1)],
                    })
                time.sleep(0.25)

            result = "success" if random.random() < 0.72 else "fail"
            history.append(result)

            with state_lock:
                state.update({
                    "status": "SUCCESS" if result == "success" else "FAIL",
                    "success_count": history.count("success"),
                    "history": list(history),
                    "message": "Пакетик в кружке!" if result == "success" else "Пакетик выскользнул",
                })
            time.sleep(1.5)

            with state_lock:
                state.update({
                    "status": "HOME",
                    "message": "Возврат манипулятора в стартовую позу HOME",
                })
            time.sleep(1.2)

        model_idx += 1


def make_jpeg_frame(cam_name: str, frame_idx: int) -> bytes:
    """Генерирует тестовый кадр 640x480 через Pillow или OpenCV (cv2)."""
    with state_lock:
        is_recording = state["status"] == "RECORDING"
        model = state["model"]
        status = state["status"]

    cx = int(320 + math.sin(frame_idx * 0.12 + (0 if cam_name == "WRIST" else 1.5)) * 140)
    cy = int(240 + math.cos(frame_idx * 0.09) * 90)

    if HAS_PIL:
        img = Image.new("RGB", (640, 480), (10, 12, 18) if is_recording else (18, 26, 40))
        draw = ImageDraw.Draw(img)

        if is_recording:
            draw.rectangle([20, 20, 620, 460], outline=(245, 158, 11), width=3)
            draw.text((225, 225), "RECORDING DATASET", fill=(245, 158, 11))
            draw.text((230, 250), f"({cam_name} released)", fill=(160, 160, 160))
        else:
            for x in range(0, 640, 80):
                draw.line([(x, 0), (x, 480)], fill=(30, 42, 62), width=1)
            for y in range(0, 480, 80):
                draw.line([(0, y), (640, y)], fill=(30, 42, 62), width=1)

            draw.ellipse([cx - 28, cy - 28, cx + 28, cy + 28], outline=(59, 130, 246), width=3)
            draw.line([(cx - 40, cy), (cx + 40, cy)], fill=(34, 197, 94), width=2)
            draw.line([(cx, cy - 40), (cx, cy + 40)], fill=(34, 197, 94), width=2)

            draw.rectangle([12, 12, 260, 56], fill=(10, 14, 22), outline=(60, 80, 110))
            draw.text((22, 20), f"MOCK {cam_name} CAM 640x480", fill=(230, 240, 255))
            draw.text((22, 36), f"{model} | {status} | #{frame_idx}", fill=(140, 190, 255))

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=75)
        return buf.getvalue()

    # Fallback на OpenCV (цвета в BGR)
    frame = np.full((480, 640, 3), (18, 12, 10) if is_recording else (40, 26, 18), dtype=np.uint8)
    if is_recording:
        cv2.rectangle(frame, (20, 20), (620, 460), (11, 158, 245), 3)
        cv2.putText(frame, "RECORDING DATASET", (170, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (11, 158, 245), 2)
        cv2.putText(frame, f"({cam_name} released)", (225, 265), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 160), 1)
    else:
        for x in range(0, 640, 80):
            cv2.line(frame, (x, 0), (x, 480), (62, 42, 30), 1)
        for y in range(0, 480, 80):
            cv2.line(frame, (0, y), (640, y), (62, 42, 30), 1)
        cv2.circle(frame, (cx, cy), 28, (246, 130, 59), 3)
        cv2.line(frame, (cx - 40, cy), (cx + 40, cy), (94, 197, 34), 2)
        cv2.line(frame, (cx, cy - 40), (cx, cy + 40), (94, 197, 34), 2)
        cv2.rectangle(frame, (12, 12), (285, 62), (22, 14, 10), -1)
        cv2.rectangle(frame, (12, 12), (285, 62), (110, 80, 60), 1)
        cv2.putText(frame, f"MOCK {cam_name} 640x480", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 240, 230), 1)
        cv2.putText(frame, f"{model} | {status} | #{frame_idx}", (20, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 190, 140), 1)

    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    return encoded.tobytes() if ok else b""


class MockHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Не засоряем консоль сотнями GET /status
        pass

    def _send_cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")

    def _send_json(self, code: int, payload_obj: dict):
        payload = json.dumps(payload_obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self._send_cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_OPTIONS(self):
        self.send_response(204)
        self._send_cors()
        self.end_headers()

    def do_POST(self):
        path = self.path.split("?")[0]
        length = int(self.headers.get("Content-Length") or 0)
        raw_body = self.rfile.read(length) if length > 0 else b""
        body = {}
        if raw_body:
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json(400, {"detail": "Invalid JSON"})
                return

        models = ("IDLE", "SmolVLA", "ACT")
        with state_lock:
            if path == "/control/model":
                req_model = body.get("model") if isinstance(body, dict) else None
                if req_model is not None:
                    matched = next((m for m in models if m.lower() == str(req_model).strip().lower()), None)
                    if not matched:
                        self._send_json(400, {"detail": f"Unknown model: {req_model}"})
                        return
                    state["model"] = matched
                else:
                    cur = state["model"] if state["model"] in models else "IDLE"
                    state["model"] = models[(models.index(cur) + 1) % len(models)]
                feedback = f"Выбрана модель: {state['model']}"
                state["message"] = feedback
            elif path == "/control/start":
                if state["attempt"] < state["max_attempts"]:
                    state["attempt"] += 1
                    state["status"] = "RUNNING"
                    state["elapsed_sec"] = 0.0
                    feedback = f"Попытка {state['attempt']}/{state['max_attempts']} запущена ({state['model']})"
                else:
                    feedback = "Достигнут лимит попыток"
                state["message"] = feedback
            elif path == "/control/result":
                success = bool(body.get("success")) if isinstance(body, dict) else False
                if len(state["history"]) < state["max_attempts"]:
                    state["history"].append("success" if success else "fail")
                    state["success_count"] = state["history"].count("success")
                    state["status"] = "SUCCESS" if success else "FAIL"
                    feedback = f"Попытка {len(state['history'])}/{state['max_attempts']}: {'успех' if success else 'провал'}"
                else:
                    feedback = "История уже заполнена"
                state["message"] = feedback
            elif path == "/control/home":
                state["status"] = "HOME"
                feedback = "Робот в позе HOME"
                state["message"] = feedback
            elif path == "/control/stop":
                state["status"] = "STOPPED"
                feedback = "Экстренная остановка"
                state["message"] = feedback
            elif path == "/control/cameras":
                is_rec = state["status"] == "RECORDING"
                target = body.get("released") if isinstance(body, dict) and "released" in body else (not is_rec)
                state["status"] = "RECORDING" if target else "IDLE"
                feedback = "Камеры освобождены для lerobot-record" if target else "Камеры захвачены сервером телеметрии"
                state["message"] = feedback
            elif path == "/control/reset":
                state["status"] = "IDLE"
                state["attempt"] = 0
                state["success_count"] = 0
                state["history"] = []
                state["elapsed_sec"] = 0.0
                feedback = "Серия из 10 попыток сброшена"
                state["message"] = feedback
            else:
                self._send_json(404, {"detail": "Not found"})
                return

            snapshot = dict(state)
            snapshot["history"] = list(state["history"])

        self._send_json(200, {"ok": True, "feedback": feedback, "state": snapshot})

    def do_GET(self):
        path = self.path.split("?")[0]

        if path == "/status":
            with state_lock:
                payload = json.dumps(state, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self._send_cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        if path in ("/video/wrist", "/video/overview"):
            if not HAS_VIDEO_ENCODER:
                self.send_response(503)
                self._send_cors()
                self.end_headers()
                self.wfile.write(b"Install Pillow or opencv-python for mock video: pip install pillow")
                return

            cam_name = "WRIST" if path.endswith("wrist") else "OVERVIEW"
            self.send_response(200)
            self._send_cors()
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()

            frame_idx = 0
            try:
                while True:
                    jpg = make_jpeg_frame(cam_name, frame_idx)
                    self.wfile.write(
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                        + jpg
                        + b"\r\n"
                    )
                    frame_idx += 1
                    time.sleep(0.06)  # ~16 FPS для лёгкого мока
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return

        # Удобство: отдаём статику из ui/, чтобы можно было открыть http://localhost:8000/
        file_map = {
            "/": ("index.html", "text/html; charset=utf-8"),
            "/index.html": ("index.html", "text/html; charset=utf-8"),
            "/control.html": ("control.html", "text/html; charset=utf-8"),
            "/logger.html": ("logger.html", "text/html; charset=utf-8"),
            "/style.css": ("style.css", "text/css; charset=utf-8"),
            "/app.js": ("app.js", "application/javascript; charset=utf-8"),
        }
        if path in file_map:
            fname, ctype = file_map[path]
            fpath = UI_DIR / fname
            if fpath.exists():
                content = fpath.read_bytes()
                self.send_response(200)
                self._send_cors()
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
                return

        self.send_response(404)
        self._send_cors()
        self.end_headers()


class MockServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


if __name__ == "__main__":
    if not HAS_VIDEO_ENCODER:
        print("[!] Pillow и OpenCV не установлены — видеопоток будет выключен. Установи: pip install pillow")

    threading.Thread(target=simulator_loop, daemon=True).start()
    server = MockServer(("127.0.0.1", PORT), MockHandler)
    print(f"Mock-сервер запущен: http://localhost:{PORT}/")
    print("Также можно открыть ui/index.html напрямую как файл.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nОстановлено.")
    finally:
        server.server_close()