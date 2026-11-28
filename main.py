"""Сервер телеметрии FastAPI и консольный раннер попыток для стенда LeRobot SO-ARM101."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
import sys
import threading
import time
from typing import Any
import webbrowser

import cv2
from fastapi import Body, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel
import uvicorn

FRAME_WIDTH = 640
FRAME_HEIGHT = 480
MAX_ATTEMPTS = 10
STREAM_INTERVAL_SEC = 1.0 / 30.0
RECONNECT_DELAY_SEC = 1.5
JPEG_QUALITY = 80
MODEL_CYCLE = ("IDLE", "SmolVLA", "ACT")
UI_DIR = Path(__file__).resolve().parent / "ui"


def _build_placeholder_jpeg(title: str, subtitle: str) -> bytes:
    """Генерирует JPEG-заглушку 640x480 с центрированным текстом."""
    frame = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), (24, 27, 34), dtype=np.uint8)
    cv2.rectangle(frame, (16, 16), (FRAME_WIDTH - 16, FRAME_HEIGHT - 16), (62, 70, 86), 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    title_scale = 0.85
    title_thickness = 2
    (title_w, title_h), _ = cv2.getTextSize(title, font, title_scale, title_thickness)
    title_x = max(24, (FRAME_WIDTH - title_w) // 2)
    title_y = (FRAME_HEIGHT // 2) - 8
    cv2.putText(
        frame,
        title,
        (title_x, title_y),
        font,
        title_scale,
        (235, 240, 248),
        title_thickness,
        cv2.LINE_AA,
    )

    sub_scale = 0.55
    sub_thickness = 1
    (sub_w, sub_h), _ = cv2.getTextSize(subtitle, font, sub_scale, sub_thickness)
    sub_x = max(24, (FRAME_WIDTH - sub_w) // 2)
    sub_y = title_y + sub_h + 20
    cv2.putText(
        frame,
        subtitle,
        (sub_x, sub_y),
        font,
        sub_scale,
        (150, 162, 182),
        sub_thickness,
        cv2.LINE_AA,
    )

    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError("Не удалось закодировать кадр-заглушку в JPEG")
    return encoded.tobytes()


class CameraWorker:
    """Фоновый захват кадров с одной камеры с хранением только последнего кадра."""

    def __init__(self, name: str, index: int, stop_event: threading.Event) -> None:
        self.name = name
        self.index = index
        self._stop_event = stop_event
        self._lock = threading.Lock()
        self._released = False
        self._fps = 0.0
        self._no_signal_jpeg = _build_placeholder_jpeg("NO SIGNAL", f"{name} (index {index})")
        self._released_jpeg = _build_placeholder_jpeg(
            "CAMERA RELEASED (RECORDING)",
            f"{name} freed for lerobot-record",
        )
        self._latest_jpeg = self._no_signal_jpeg
        self._thread = threading.Thread(
            target=self._capture_loop,
            name=f"camera-{name.lower().replace(' ', '-')}",
            daemon=True,
        )

    def start(self) -> None:
        """Запускает поток чтения камеры."""
        self._thread.start()

    def set_released(self, released: bool) -> None:
        """Переключает режим освобождения камеры для внешнего процесса."""
        with self._lock:
            self._released = released
            if released:
                self._fps = 0.0
                self._latest_jpeg = self._released_jpeg
            else:
                self._latest_jpeg = self._no_signal_jpeg

    def is_released(self) -> bool:
        """Возвращает True, если камера освобождена для lerobot-record."""
        with self._lock:
            return self._released

    def get_latest_jpeg(self) -> bytes:
        """Возвращает последний актуальный JPEG-кадр."""
        with self._lock:
            return self._latest_jpeg

    def get_fps(self) -> float:
        """Возвращает текущий измеренный FPS камеры."""
        with self._lock:
            return self._fps

    def stop(self, timeout: float = 2.0) -> None:
        """Ожидает завершения потока камеры."""
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def _open_capture(self) -> cv2.VideoCapture:
        if sys.platform == "win32":
            cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(self.index)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        return cap

    def _release_capture(self, cap: cv2.VideoCapture | None) -> None:
        if cap is not None:
            cap.release()

    def _capture_loop(self) -> None:
        cap: cv2.VideoCapture | None = None
        last_frame_ts: float | None = None
        ema_fps = 0.0

        try:
            while not self._stop_event.is_set():
                if self.is_released():
                    if cap is not None:
                        self._release_capture(cap)
                        cap = None
                        last_frame_ts = None
                        ema_fps = 0.0
                    self._stop_event.wait(0.1)
                    continue

                if cap is None or not cap.isOpened():
                    self._release_capture(cap)
                    cap = self._open_capture()
                    if not cap.isOpened():
                        self._release_capture(cap)
                        cap = None
                        last_frame_ts = None
                        ema_fps = 0.0
                        with self._lock:
                            self._fps = 0.0
                            self._latest_jpeg = self._no_signal_jpeg
                        self._stop_event.wait(RECONNECT_DELAY_SEC)
                        continue

                if self._stop_event.is_set():
                    break

                ok, frame = cap.read()
                if not ok or frame is None:
                    self._release_capture(cap)
                    cap = None
                    last_frame_ts = None
                    ema_fps = 0.0
                    with self._lock:
                        self._fps = 0.0
                        if not self._released:
                            self._latest_jpeg = self._no_signal_jpeg
                    self._stop_event.wait(RECONNECT_DELAY_SEC)
                    continue

                if frame.shape[1] != FRAME_WIDTH or frame.shape[0] != FRAME_HEIGHT:
                    frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_AREA)

                encoded_ok, encoded = cv2.imencode(
                    ".jpg",
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
                )
                if not encoded_ok:
                    continue

                now = time.monotonic()
                if last_frame_ts is not None:
                    dt = now - last_frame_ts
                    if dt > 0.0:
                        inst_fps = 1.0 / dt
                        ema_fps = inst_fps if ema_fps == 0.0 else (0.8 * ema_fps + 0.2 * inst_fps)
                last_frame_ts = now

                jpeg_bytes = encoded.tobytes()
                with self._lock:
                    if not self._released:
                        self._latest_jpeg = jpeg_bytes
                        self._fps = round(ema_fps, 1)
        finally:
            self._release_capture(cap)
            with self._lock:
                self._fps = 0.0


class TelemetryState:
    """Потокобезопасное состояние телеметрии стенда."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model = "IDLE"
        self._status = "IDLE"
        self._attempt = 0
        self._max_attempts = MAX_ATTEMPTS
        self._success_count = 0
        self._history: list[str] = []
        self._elapsed_sec = 0.0
        self._run_started_at: float | None = None
        self._message = "Ожидание запуска"
        self._cameras_released = False

    def _freeze_elapsed_locked(self) -> None:
        if self._run_started_at is not None:
            self._elapsed_sec = round(max(0.0, time.monotonic() - self._run_started_at), 2)
            self._run_started_at = None

    def cycle_model(self) -> str:
        """Переключает активную модель: IDLE -> SmolVLA -> ACT -> IDLE."""
        with self._lock:
            next_idx = (MODEL_CYCLE.index(self._model) + 1) % len(MODEL_CYCLE)
            self._model = MODEL_CYCLE[next_idx]
            self._message = f"Выбрана модель: {self._model}"
            return self._message

    def set_model(self, model: str) -> str:
        """Устанавливает указанную модель из MODEL_CYCLE."""
        normalized = {name.lower(): name for name in MODEL_CYCLE}.get(model.strip().lower())
        if normalized is None:
            allowed = ", ".join(MODEL_CYCLE)
            raise ValueError(f"Неизвестная модель {model!r}. Допустимые: {allowed}")
        with self._lock:
            self._model = normalized
            self._message = f"Выбрана модель: {self._model}"
            return self._message

    def start_attempt(self) -> str:
        """Запускает новую попытку и сбрасывает таймер."""
        with self._lock:
            if self._attempt >= self._max_attempts:
                self._message = f"Достигнут лимит {self._max_attempts}/{self._max_attempts} попыток. Нажмите [r] для сброса."
                return self._message
            self._attempt += 1
            self._status = "RUNNING"
            self._elapsed_sec = 0.0
            self._run_started_at = time.monotonic()
            self._message = f"Попытка {self._attempt}/{self._max_attempts} запущена ({self._model})"
            return self._message

    def record_result(self, success: bool) -> str:
        """Фиксирует результат попытки (SUCCESS или FAIL)."""
        with self._lock:
            if len(self._history) >= self._max_attempts:
                self._message = f"История уже содержит {self._max_attempts} попыток. Нажмите [r] для сброса."
                return self._message
            self._freeze_elapsed_locked()
            if self._attempt <= len(self._history):
                self._attempt = len(self._history) + 1
            if success:
                self._status = "SUCCESS"
                self._success_count += 1
                self._history.append("success")
                self._message = f"Попытка {len(self._history)}/{self._max_attempts}: успех"
            else:
                self._status = "FAIL"
                self._history.append("fail")
                self._message = f"Попытка {len(self._history)}/{self._max_attempts}: провал"
            return self._message

    def set_home(self) -> str:
        """Переводит статус стенда в HOME."""
        with self._lock:
            self._freeze_elapsed_locked()
            self._status = "HOME"
            self._message = "Робот в позе HOME"
            return self._message

    def emergency_stop(self) -> str:
        """Переводит статус стенда в STOPPED."""
        with self._lock:
            self._freeze_elapsed_locked()
            self._status = "STOPPED"
            self._message = "Экстренная остановка"
            return self._message

    def set_cameras_released(self, released: bool | None = None) -> tuple[bool, str]:
        """Устанавливает или переключает флаг освобождения камер."""
        with self._lock:
            self._cameras_released = (not self._cameras_released) if released is None else released
            if self._cameras_released:
                self._message = "Камеры освобождены для lerobot-record"
            else:
                self._message = "Камеры захвачены сервером телеметрии"
            return self._cameras_released, self._message

    def toggle_cameras(self) -> tuple[bool, str]:
        """Переключает флаг освобождения камер."""
        return self.set_cameras_released(None)

    def reset_series(self) -> str:
        """Сбрасывает серию из 10 попыток в исходное состояние."""
        with self._lock:
            self._status = "IDLE"
            self._attempt = 0
            self._success_count = 0
            self._history.clear()
            self._elapsed_sec = 0.0
            self._run_started_at = None
            self._message = "Серия из 10 попыток сброшена"
            return self._message

    def snapshot(self, fps: float) -> dict[str, Any]:
        """Возвращает сериализуемый снимок статуса строго по контракту API."""
        with self._lock:
            if self._status == "RUNNING" and self._run_started_at is not None:
                elapsed = round(max(0.0, time.monotonic() - self._run_started_at), 2)
            else:
                elapsed = round(self._elapsed_sec, 2)
            return {
                "model": self._model,
                "status": self._status,
                "attempt": self._attempt,
                "max_attempts": self._max_attempts,
                "success_count": self._success_count,
                "history": list(self._history),
                "fps": round(fps, 1),
                "elapsed_sec": elapsed,
                "message": self._message,
            }

    def cameras_released(self) -> bool:
        """Возвращает текущее состояние захвата камер."""
        with self._lock:
            return self._cameras_released


async def _mjpeg_stream(
    camera: CameraWorker,
    stop_event: threading.Event,
) -> AsyncIterator[bytes]:
    """Генератор MJPEG-потока без накопления кадров."""
    while not stop_event.is_set():
        frame_bytes = camera.get_latest_jpeg()
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + frame_bytes
            + b"\r\n"
        )
        await asyncio.sleep(STREAM_INTERVAL_SEC)


def _install_win_connection_reset_filter() -> None:
    """Подавляет шумный traceback WinError 10054 в ProactorEventLoop при обрыве клиента."""
    loop = asyncio.get_running_loop()
    prev_handler = loop.get_exception_handler()

    def _handler(target_loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
        exc = context.get("exception")
        if isinstance(exc, ConnectionResetError) and getattr(exc, "winerror", None) == 10054:
            return
        if prev_handler is not None:
            prev_handler(target_loop, context)
        else:
            target_loop.default_exception_handler(context)

    loop.set_exception_handler(_handler)


@asynccontextmanager
async def _app_lifespan(_app: FastAPI) -> AsyncIterator[None]:
    _install_win_connection_reset_filter()
    yield


class ModelControlRequest(BaseModel):
    """Запрос на выбор модели или циклическое переключение."""

    model: str | None = None


class ResultControlRequest(BaseModel):
    """Запрос на фиксацию результата попытки."""

    success: bool


class CamerasControlRequest(BaseModel):
    """Запрос на захват или освобождение камер."""

    released: bool | None = None


def _build_status_snapshot(
    state: TelemetryState,
    wrist_cam: CameraWorker,
    overview_cam: CameraWorker,
) -> dict[str, Any]:
    """Собирает текущий снимок состояния с усреднённым FPS активных камер."""
    active_fps = [fps for fps in (wrist_cam.get_fps(), overview_cam.get_fps()) if fps > 0.0]
    avg_fps = sum(active_fps) / len(active_fps) if active_fps else 0.0
    return state.snapshot(fps=avg_fps)


def create_app(
    state: TelemetryState,
    wrist_cam: CameraWorker,
    overview_cam: CameraWorker,
    stop_event: threading.Event,
) -> FastAPI:
    """Создаёт FastAPI-приложение с CORS, телеметрией, управлением, MJPEG-стримами и статикой UI."""
    app = FastAPI(title="LeRobot SO-ARM101 Telemetry Server", lifespan=_app_lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _control_payload(feedback: str) -> dict[str, Any]:
        return {
            "ok": True,
            "feedback": feedback,
            "state": _build_status_snapshot(state, wrist_cam, overview_cam),
        }

    @app.get("/status")
    def get_status() -> dict[str, Any]:
        return _build_status_snapshot(state, wrist_cam, overview_cam)

    @app.post("/control/model")
    def control_model(payload: ModelControlRequest | None = Body(default=None)) -> dict[str, Any]:
        if payload is not None and payload.model is not None:
            try:
                feedback = state.set_model(payload.model)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        else:
            feedback = state.cycle_model()
        return _control_payload(feedback)

    @app.post("/control/start")
    def control_start() -> dict[str, Any]:
        return _control_payload(state.start_attempt())

    @app.post("/control/result")
    def control_result(payload: ResultControlRequest) -> dict[str, Any]:
        return _control_payload(state.record_result(success=payload.success))

    @app.post("/control/home")
    def control_home() -> dict[str, Any]:
        return _control_payload(state.set_home())

    @app.post("/control/stop")
    def control_stop() -> dict[str, Any]:
        return _control_payload(state.emergency_stop())

    @app.post("/control/cameras")
    def control_cameras(payload: CamerasControlRequest | None = Body(default=None)) -> dict[str, Any]:
        target_released = None if payload is None else payload.released
        released, feedback = state.set_cameras_released(target_released)
        wrist_cam.set_released(released)
        overview_cam.set_released(released)
        return _control_payload(feedback)

    @app.post("/control/reset")
    def control_reset() -> dict[str, Any]:
        return _control_payload(state.reset_series())

    @app.get("/video/wrist")
    def stream_wrist() -> StreamingResponse:
        return StreamingResponse(
            _mjpeg_stream(wrist_cam, stop_event),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    @app.get("/video/overview")
    def stream_overview() -> StreamingResponse:
        return StreamingResponse(
            _mjpeg_stream(overview_cam, stop_event),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    if UI_DIR.is_dir():
        app.mount("/", StaticFiles(directory=UI_DIR, html=True), name="ui")

    return app


def _build_ui_url(host: str, port: int) -> str:
    """Возвращает локальный URL для открытия дашборда в браузере."""
    browser_host = "localhost" if host in ("0.0.0.0", "::", "") else host
    base = f"http://{browser_host}:{port}"
    return f"{base}/" if port == 8000 else f"{base}/?api={base}"


def _print_console_menu(
    state: TelemetryState,
    wrist_cam: CameraWorker,
    overview_cam: CameraWorker,
    host: str,
    port: int,
    last_feedback: str,
) -> None:
    snap = _build_status_snapshot(state, wrist_cam, overview_cam)
    cam_state = "ОСВОБОЖДЕНЫ (lerobot-record)" if state.cameras_released() else "ЗАХВАЧЕНЫ"

    print("\n" + "=" * 64)
    print(f"LeRobot SO-ARM101 Telemetry | UI: {_build_ui_url(host, port)}")
    print(
        f"Модель: {snap['model']} | Статус: {snap['status']} | "
        f"Попытка: {snap['attempt']}/{snap['max_attempts']} | "
        f"Успехов: {snap['success_count']} | FPS: {snap['fps']}"
    )
    print(f"Камеры: {cam_state} | Время попытки: {snap['elapsed_sec']:.2f} с")
    if snap["history"]:
        print(f"История: {', '.join(snap['history'])}")
    if last_feedback:
        print(f"-> {last_feedback}")
    print("-" * 64)
    print(
        "[1] Модель (IDLE/SmolVLA/ACT)  "
        "[s] Старт попытки  "
        "[+] Успех  "
        "[-] Провал\n"
        "[h] Поза HOME  "
        "[x] Экстренный стоп  "
        "[c] Камеры (захват/сброс)  "
        "[r] Сброс серии\n"
        "[q] Выход (Ctrl+C)"
    )


def _run_console(
    state: TelemetryState,
    wrist_cam: CameraWorker,
    overview_cam: CameraWorker,
    stop_event: threading.Event,
    host: str,
    port: int,
) -> None:
    feedback = "Сервер телеметрии запущен"
    while not stop_event.is_set():
        _print_console_menu(state, wrist_cam, overview_cam, host, port, feedback)
        try:
            cmd = input("Команда > ").strip().lower()
        except EOFError:
            break

        if cmd == "1":
            feedback = state.cycle_model()
        elif cmd == "s":
            feedback = state.start_attempt()
        elif cmd == "+":
            feedback = state.record_result(success=True)
        elif cmd == "-":
            feedback = state.record_result(success=False)
        elif cmd == "h":
            feedback = state.set_home()
        elif cmd == "x":
            feedback = state.emergency_stop()
        elif cmd == "c":
            released, feedback = state.toggle_cameras()
            wrist_cam.set_released(released)
            overview_cam.set_released(released)
        elif cmd == "r":
            feedback = state.reset_series()
        elif cmd == "q":
            print("Завершение работы...")
            break
        elif cmd == "":
            feedback = ""
        else:
            feedback = f"Неизвестная команда: {cmd!r}"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Сервер телеметрии и консольный раннер попыток для LeRobot SO-ARM101",
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Хост HTTP-сервера (по умолчанию 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Порт HTTP-сервера (по умолчанию 8000)",
    )
    parser.add_argument(
        "--wrist-cam",
        type=int,
        default=0,
        help="Индекс камеры на клешне (по умолчанию 0)",
    )
    parser.add_argument(
        "--overview-cam",
        type=int,
        default=1,
        help="Индекс внешней обзорной камеры (по умолчанию 1)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Не открывать веб-дашборд автоматически в браузере",
    )
    return parser.parse_args()


def _open_ui_when_ready(
    server: uvicorn.Server,
    server_thread: threading.Thread,
    stop_event: threading.Event,
    url: str,
) -> None:
    """Дожидается старта uvicorn (до 3 с) и открывает UI в браузере."""
    deadline = time.monotonic() + 3.0
    while not server.started and server_thread.is_alive() and not stop_event.is_set():
        if time.monotonic() >= deadline:
            return
        time.sleep(0.05)
    if server.started and not stop_event.is_set():
        webbrowser.open(url)


def main() -> None:
    """Точка входа: запускает камеры, FastAPI в daemon-потоке и консольное меню."""
    args = _parse_args()
    stop_event = threading.Event()
    state = TelemetryState()

    wrist_cam = CameraWorker("WRIST CAM", args.wrist_cam, stop_event)
    overview_cam = CameraWorker("OVERVIEW CAM", args.overview_cam, stop_event)

    app = create_app(state, wrist_cam, overview_cam, stop_event)
    config = uvicorn.Config(
        app,
        host=args.host,
        port=args.port,
        access_log=False,
        log_level="warning",
    )
    server = uvicorn.Server(config)
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]

    server_thread = threading.Thread(
        target=server.run,
        name="uvicorn-telemetry",
        daemon=True,
    )

    try:
        wrist_cam.start()
        overview_cam.start()
        server_thread.start()
        if UI_DIR.is_dir() and not args.no_browser:
            _open_ui_when_ready(
                server,
                server_thread,
                stop_event,
                _build_ui_url(args.host, args.port),
            )
        _run_console(state, wrist_cam, overview_cam, stop_event, args.host, args.port)
    except KeyboardInterrupt:
        print("\nПолучен сигнал прерывания (Ctrl+C). Остановка...")
    finally:
        stop_event.set()
        server.should_exit = True
        server_thread.join(timeout=0.8)
        if server_thread.is_alive():
            server.force_exit = True
            server_thread.join(timeout=1.0)

        deadline = time.monotonic() + 2.5
        for cam in (wrist_cam, overview_cam):
            cam.stop(timeout=max(0.0, deadline - time.monotonic()))
        print("Камеры освобождены, сервер остановлен.")


if __name__ == "__main__":
    main()
