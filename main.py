"""Сервер телеметрии FastAPI и консольный раннер попыток для стенда LeRobot SO-ARM101."""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import dataclasses
import inspect
import json
import math
import os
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
SERVO_JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
SERVO_HISTORY_LEN = 120
SERVO_POLL_INTERVAL_SEC = 0.15
DEFAULT_WRIST_CAM = 3
DEFAULT_OVERVIEW_CAM = 2
DEFAULT_ROBOT_ID = "so101_follower_main"
DEFAULT_ACT_POLICY = "ridemaur/TeamGeorge-act-step-20000"
DEFAULT_POLICY_DEVICE = "cpu"
DEFAULT_TASK = "Put the tea bag into the mug"
DEFAULT_EPISODE_TIME_SEC = 60
DEFAULT_NUM_READ_RETRIES = 5
MAX_PARK_SPEED_DEG_PER_SEC = 25.0
PARK_STEP_HZ = 30.0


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
        self._cond = threading.Condition(self._lock)
        self._camera_closed_event = threading.Event()
        self._camera_closed_event.set()
        self._released = False
        self._external_mode = False
        self._pending_external_frame: tuple[np.ndarray, bool] | None = None
        self._fps = 0.0
        self._no_signal_jpeg = _build_placeholder_jpeg("NO SIGNAL", f"{name} (index {index})")
        self._released_jpeg = _build_placeholder_jpeg(
            "CAMERA RELEASED",
            f"{name} freed for external process",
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
        with self._cond:
            was_parked = self._released or self._external_mode
            self._released = released
            self._pending_external_frame = None
            if released:
                self._fps = 0.0
                self._latest_jpeg = self._released_jpeg
                if self._thread.is_alive() and not was_parked:
                    self._camera_closed_event.clear()
            elif not self._external_mode:
                self._latest_jpeg = self._no_signal_jpeg
            self._cond.notify_all()

    def set_external_mode(self, enabled: bool) -> None:
        """Переключает камеру в режим приёма кадров от встроенного раннера lerobot."""
        with self._cond:
            was_parked = self._released or self._external_mode
            self._external_mode = enabled
            self._pending_external_frame = None
            if enabled:
                if self._thread.is_alive() and not was_parked:
                    self._camera_closed_event.clear()
            elif not self._released:
                self._fps = 0.0
            self._cond.notify_all()

    def submit_external_frame(self, frame: np.ndarray, is_rgb: bool = True) -> None:
        """Передаёт последний кадр из цикла инференса без блокировки управляющего потока."""
        with self._cond:
            if not self._external_mode or self._released:
                return
            self._pending_external_frame = (frame, is_rgb)
            self._cond.notify_all()

    def is_released(self) -> bool:
        """Возвращает True, если камера освобождена вручную."""
        with self._lock:
            return self._released

    def wait_released(self, timeout: float = 2.0) -> bool:
        """Ожидает фактического закрытия cv2.VideoCapture перед подключением SOFollower."""
        return self._camera_closed_event.wait(timeout=timeout)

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
        with self._cond:
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def _open_capture(self) -> cv2.VideoCapture:
        if sys.platform == "win32":
            cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(self.index)
        if cap.isOpened():
            self._camera_closed_event.clear()
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        return cap

    def _release_capture(self, cap: cv2.VideoCapture | None) -> None:
        if cap is not None:
            cap.release()
        self._camera_closed_event.set()

    def _wait_interruptible(self, delay: float) -> None:
        deadline = time.monotonic() + delay
        with self._cond:
            while not self._stop_event.is_set() and not self._released and not self._external_mode:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                self._cond.wait(timeout=min(remaining, 0.1))

    def _encode_and_store_frame(
        self,
        frame: np.ndarray,
        is_rgb: bool,
        last_frame_ts: float | None,
        ema_fps: float,
    ) -> tuple[float | None, float]:
        if is_rgb and frame.ndim == 3 and frame.shape[2] == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        if frame.shape[1] != FRAME_WIDTH or frame.shape[0] != FRAME_HEIGHT:
            frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_AREA)

        encoded_ok, encoded = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
        )
        if not encoded_ok:
            return last_frame_ts, ema_fps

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
        return last_frame_ts, ema_fps

    def _capture_loop(self) -> None:
        cap: cv2.VideoCapture | None = None
        last_frame_ts: float | None = None
        ema_fps = 0.0

        try:
            while not self._stop_event.is_set():
                with self._cond:
                    released = self._released
                    external_mode = self._external_mode

                if released:
                    if cap is not None:
                        self._release_capture(cap)
                        cap = None
                        last_frame_ts = None
                        ema_fps = 0.0
                    else:
                        self._camera_closed_event.set()
                    with self._cond:
                        if self._released and not self._stop_event.is_set():
                            self._cond.wait(timeout=0.1)
                    continue

                if external_mode:
                    if cap is not None:
                        self._release_capture(cap)
                        cap = None
                        last_frame_ts = None
                        ema_fps = 0.0
                    else:
                        self._camera_closed_event.set()
                    pending: tuple[np.ndarray, bool] | None = None
                    with self._cond:
                        if (
                            self._external_mode
                            and not self._released
                            and not self._stop_event.is_set()
                            and self._pending_external_frame is None
                        ):
                            self._cond.wait(timeout=0.1)
                        if self._pending_external_frame is not None:
                            pending = self._pending_external_frame
                            self._pending_external_frame = None
                    if pending is not None:
                        ext_frame, is_rgb = pending
                        last_frame_ts, ema_fps = self._encode_and_store_frame(
                            ext_frame,
                            is_rgb=is_rgb,
                            last_frame_ts=last_frame_ts,
                            ema_fps=ema_fps,
                        )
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
                            if not self._released and not self._external_mode:
                                self._latest_jpeg = self._no_signal_jpeg
                        self._wait_interruptible(RECONNECT_DELAY_SEC)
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
                        if not self._released and not self._external_mode:
                            self._latest_jpeg = self._no_signal_jpeg
                    self._wait_interruptible(RECONNECT_DELAY_SEC)
                    continue

                last_frame_ts, ema_fps = self._encode_and_store_frame(
                    frame,
                    is_rgb=False,
                    last_frame_ts=last_frame_ts,
                    ema_fps=ema_fps,
                )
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
                self._message = "Камеры освобождены для внешнего процесса"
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

    def current_model(self) -> str:
        """Возвращает имя выбранной модели."""
        with self._lock:
            return self._model

    def current_attempt(self) -> int:
        """Возвращает номер текущей попытки."""
        with self._lock:
            return self._attempt

    def can_start_attempt(self) -> tuple[bool, str]:
        """Проверяет, можно ли начать следующую попытку в серии."""
        with self._lock:
            if self._attempt >= self._max_attempts:
                return (
                    False,
                    f"Достигнут лимит {self._max_attempts}/{self._max_attempts} попыток. Нажмите [r] для сброса.",
                )
            return True, ""

    def set_message(self, message: str) -> None:
        """Обновляет текстовое сообщение статуса."""
        with self._lock:
            self._message = message

    def freeze_elapsed(self) -> None:
        """Фиксирует прошедшее время активной попытки."""
        with self._lock:
            self._freeze_elapsed_locked()

    def restart_timer(self) -> None:
        """Перезапускает отсчёт времени активной попытки (после загрузки модели)."""
        with self._lock:
            if self._status == "RUNNING":
                self._elapsed_sec = 0.0
                self._run_started_at = time.monotonic()


def _normalize_servo_dict(raw: dict[str, Any] | None) -> dict[str, float]:
    """Приводит ключи словаря серв (с суффиксом .pos или без) к каноническим именам."""
    result: dict[str, float] = {}
    if not raw:
        return result
    for key, value in raw.items():
        joint = key[:-4] if key.endswith(".pos") else key
        if joint in SERVO_JOINTS and isinstance(value, (int, float)):
            result[joint] = round(float(value), 2)
    return result


class ServoTelemetryStore:
    """Потокобезопасный кольцевой буфер телеметрии 6 сервоприводов."""

    def __init__(self, initial_status: str = "no_port") -> None:
        self._lock = threading.Lock()
        self._started_at = time.monotonic()
        self._status = initial_status
        self._error: str | None = None
        self._samples: deque[dict[str, Any]] = deque(maxlen=SERVO_HISTORY_LEN)

    def set_status(self, status: str, error: str | None = None) -> None:
        """Обновляет состояние источника данных серв."""
        with self._lock:
            self._status = status
            self._error = error

    def record_sample(
        self,
        positions: dict[str, Any],
        loads: dict[str, Any] | None = None,
        voltages: dict[str, Any] | None = None,
        status: str | None = None,
    ) -> dict[str, Any]:
        """Добавляет новый срез углов/нагрузки/напряжения в буфер."""
        norm_pos = _normalize_servo_dict(positions)
        norm_loads = _normalize_servo_dict(loads)
        norm_voltages = _normalize_servo_dict(voltages)
        sample = {
            "t": round(max(0.0, time.monotonic() - self._started_at), 2),
            "positions": norm_pos,
            "loads": norm_loads,
            "voltages": norm_voltages,
        }
        with self._lock:
            if status is not None:
                self._status = status
                self._error = None
            self._samples.append(sample)
            return sample

    def snapshot(self) -> dict[str, Any]:
        """Возвращает текущую историю и последний срез для GET /servos."""
        with self._lock:
            latest = self._samples[-1] if self._samples else None
            return {
                "status": self._status,
                "error": self._error,
                "joints": list(SERVO_JOINTS),
                "latest": latest,
                "samples": list(self._samples),
            }


def _build_so_follower_config(
    config_cls: Any,
    *,
    port: str,
    robot_id: str,
    cameras: dict[str, Any] | None = None,
    num_read_retries: int = DEFAULT_NUM_READ_RETRIES,
    max_relative_target: float | None = None,
    disable_torque_on_disconnect: bool = True,
) -> Any:
    """Создаёт SOFollowerRobotConfig, передавая только поддерживаемые текущей версией lerobot поля."""
    kwargs: dict[str, Any] = {
        "port": port,
        "id": robot_id,
        "use_degrees": True,
    }
    if cameras is not None:
        kwargs["cameras"] = cameras
    field_names = {f.name for f in dataclasses.fields(config_cls)} if dataclasses.is_dataclass(config_cls) else set()
    if "num_read_retries" in field_names:
        kwargs["num_read_retries"] = max(0, int(num_read_retries))
    if "max_relative_target" in field_names and max_relative_target is not None:
        kwargs["max_relative_target"] = max_relative_target
    if "disable_torque_on_disconnect" in field_names:
        kwargs["disable_torque_on_disconnect"] = disable_torque_on_disconnect
    return config_cls(**kwargs)


def _extract_joint_action_pose(obs: dict[str, Any] | None) -> dict[str, float]:
    """Извлекает словарь углов `<joint>.pos` из наблюдения SOFollower."""
    if not obs:
        return {}
    pose: dict[str, float] = {}
    for joint in SERVO_JOINTS:
        key = f"{joint}.pos"
        val = obs.get(key)
        if val is None:
            val = obs.get(joint)
        if isinstance(val, (int, float)):
            pose[key] = float(val)
    return pose


def _parse_home_pose_arg(raw: str) -> dict[str, float] | None:
    """Разбирает --home-pose из JSON-словаря или 6 чисел через запятую."""
    text = raw.strip()
    if not text:
        return None
    if text.startswith("{"):
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("JSON для --home-pose должен быть объектом")
        pose: dict[str, float] = {}
        for k, v in parsed.items():
            joint = k[:-4] if k.endswith(".pos") else k
            if joint in SERVO_JOINTS:
                pose[f"{joint}.pos"] = float(v)
        if len(pose) != len(SERVO_JOINTS):
            raise ValueError("В --home-pose должны быть заданы все 6 суставов")
        return pose

    parts = [p.strip() for p in text.split(",") if p.strip()]
    if len(parts) != len(SERVO_JOINTS):
        raise ValueError(f"--home-pose ожидает {len(SERVO_JOINTS)} углов через запятую или JSON")
    return {f"{joint}.pos": float(val) for joint, val in zip(SERVO_JOINTS, parts)}


def _smooth_move_robot(
    robot: Any,
    target_pose: dict[str, float],
    stop_check: Any,
    max_deg_per_sec: float = MAX_PARK_SPEED_DEG_PER_SEC,
) -> None:
    """Плавно переводит манипулятор к target_pose по косинусному профилю без резких скачков."""
    obs = robot.get_observation()
    current = _extract_joint_action_pose(obs)
    if not current or not target_pose:
        return
    common_keys = [k for k in target_pose if k in current]
    if not common_keys:
        return

    max_delta = max(abs(target_pose[k] - current[k]) for k in common_keys)
    if max_delta < 0.5:
        robot.send_action({k: target_pose[k] for k in common_keys})
        return

    duration = max(0.3, max_delta / max(1.0, max_deg_per_sec))
    steps = max(1, int(math.ceil(duration * PARK_STEP_HZ)))
    step_dt = 1.0 / PARK_STEP_HZ
    for step in range(1, steps + 1):
        if stop_check():
            break
        alpha = 0.5 * (1.0 - math.cos(math.pi * step / steps))
        cmd = {k: current[k] + (target_pose[k] - current[k]) * alpha for k in common_keys}
        robot.send_action(cmd)
        time.sleep(step_dt)


def _safe_sync_read_robot(robot: Any, reg: str) -> dict[str, float]:
    """Безопасно считывает регистр шины сервоприводов STS3215."""
    if not hasattr(robot, "bus") or not hasattr(robot.bus, "sync_read"):
        return {}
    try:
        raw = robot.bus.sync_read(reg)
    except Exception:
        return {}
    return raw if isinstance(raw, dict) else {}


def _disconnect_robot_safe(robot: Any) -> None:
    """Безопасно отключает SOFollower, подавляя ошибки закрытия."""
    if robot is not None:
        try:
            robot.disconnect()
        except Exception:
            pass


class _LeRobotAPI:
    """Контейнер лениво импортируемых компонентов публичного Python API lerobot."""

    def __init__(self) -> None:
        import torch
        from lerobot.cameras.configs import ColorMode
        try:
            from lerobot.cameras.opencv import OpenCVCameraConfig
        except ImportError:
            from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        from lerobot.policies.utils import make_robot_action
        from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig

        try:
            from lerobot.datasets.utils import hw_to_dataset_features
        except ImportError:
            from lerobot.utils.feature_utils import hw_to_dataset_features

        try:
            from lerobot.utils.feature_utils import build_dataset_frame
        except ImportError:
            from lerobot.datasets.utils import build_dataset_frame

        try:
            from lerobot.utils.constants import OBS_STR
        except ImportError:
            OBS_STR = "observation"

        try:
            from lerobot.utils.control_utils import predict_action
        except ImportError:
            from lerobot.common.robot_devices.control_utils import predict_action

        try:
            from lerobot.utils.robot_utils import precise_sleep
        except ImportError:
            precise_sleep = time.sleep

        try:
            from lerobot.utils.utils import get_safe_torch_device
        except ImportError:
            get_safe_torch_device = None

        self.torch = torch
        self.ColorMode = ColorMode
        self.OpenCVCameraConfig = OpenCVCameraConfig
        self.PreTrainedConfig = PreTrainedConfig
        self.get_policy_class = get_policy_class
        self.make_pre_post_processors = make_pre_post_processors
        self.make_robot_action = make_robot_action
        self.SOFollower = SOFollower
        self.SOFollowerRobotConfig = SOFollowerRobotConfig
        self.hw_to_dataset_features = hw_to_dataset_features
        self.build_dataset_frame = build_dataset_frame
        self.OBS_STR = OBS_STR
        self.predict_action = predict_action
        self.precise_sleep = precise_sleep
        self.get_safe_torch_device = get_safe_torch_device


class ServoMonitor:
    """Фоновый опрос SOFollower при простое с передачей COM-порта раннеру инференса."""

    def __init__(
        self,
        store: ServoTelemetryStore,
        stop_event: threading.Event,
        robot_port: str,
        robot_id: str,
        mock_servos: bool = False,
        enabled: bool = True,
        num_read_retries: int = DEFAULT_NUM_READ_RETRIES,
        disable_torque_on_idle: bool = True,
    ) -> None:
        self._store = store
        self._stop_event = stop_event
        self._robot_port = robot_port.strip()
        self._robot_id = robot_id.strip() or DEFAULT_ROBOT_ID
        self._mock_servos = mock_servos
        self._enabled = enabled and (mock_servos or bool(self._robot_port))
        self._num_read_retries = max(0, int(num_read_retries))
        self._disable_torque_on_idle = disable_torque_on_idle
        self._paused = False
        self._pause_cond = threading.Condition()
        self._port_free_event = threading.Event()
        self._port_free_event.set()
        self._latest_pose_lock = threading.Lock()
        self._latest_pose: dict[str, float] = {}
        self._thread = threading.Thread(target=self._run_loop, name="servo-monitor", daemon=True)

    @property
    def store(self) -> ServoTelemetryStore:
        """Возвращает хранилище телеметрии сервоприводов."""
        return self._store

    def latest_pose(self) -> dict[str, float]:
        """Возвращает последнюю считанную позу (<joint>.pos) из простоя."""
        with self._latest_pose_lock:
            return dict(self._latest_pose)

    def start(self) -> None:
        """Запускает поток опроса сервоприводов, если он включён."""
        if not self._enabled:
            self._store.set_status("no_port")
            return
        self._store.set_status("mock" if self._mock_servos else "connecting")
        self._thread.start()

    def pause_for_inference(self, timeout: float = 3.0) -> bool:
        """Приостанавливает опрос и ждёт освобождения COM-порта перед подключением раннера."""
        if not self._enabled or self._mock_servos:
            return True
        with self._pause_cond:
            self._paused = True
            self._pause_cond.notify_all()
        return self._port_free_event.wait(timeout=timeout)

    def resume_after_inference(self) -> None:
        """Возобновляет опрос серв после завершения инференса."""
        if not self._enabled or self._mock_servos:
            return
        with self._pause_cond:
            self._paused = False
            self._pause_cond.notify_all()
        self._store.set_status("connecting")

    def stop(self, timeout: float = 2.0) -> None:
        """Ожидает завершения потока мониторинга серв."""
        with self._pause_cond:
            self._pause_cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def _is_paused(self) -> bool:
        with self._pause_cond:
            return self._paused

    def _wait_step(self, delay: float) -> None:
        deadline = time.monotonic() + delay
        with self._pause_cond:
            while not self._stop_event.is_set() and not self._paused:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                self._pause_cond.wait(timeout=min(remaining, 0.1))

    def _run_loop(self) -> None:
        if self._mock_servos:
            self._run_mock_loop()
            return

        try:
            from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig
        except ImportError:
            self._store.set_status("lerobot_unavailable", "Пакет lerobot не найден в текущем окружении")
            return

        robot: Any = None
        try:
            while not self._stop_event.is_set():
                if self._is_paused():
                    if robot is not None:
                        _disconnect_robot_safe(robot)
                        robot = None
                    self._port_free_event.set()
                    with self._pause_cond:
                        if self._paused and not self._stop_event.is_set():
                            self._pause_cond.wait(timeout=0.1)
                    continue

                if robot is None:
                    try:
                        self._port_free_event.clear()
                        cfg = _build_so_follower_config(
                            SOFollowerRobotConfig,
                            port=self._robot_port,
                            robot_id=self._robot_id,
                            num_read_retries=self._num_read_retries,
                            disable_torque_on_disconnect=True,
                        )
                        robot = SOFollower(cfg)
                        robot.connect(calibrate=False)
                        if (
                            self._disable_torque_on_idle
                            and hasattr(robot, "bus")
                            and hasattr(robot.bus, "disable_torque")
                        ):
                            robot.bus.disable_torque()
                    except Exception as exc:
                        _disconnect_robot_safe(robot)
                        robot = None
                        self._port_free_event.set()
                        self._store.set_status("error", f"COM {self._robot_port}: {exc}")
                        self._wait_step(1.5)
                        continue

                try:
                    obs = robot.get_observation()
                    pose = _extract_joint_action_pose(obs)
                    if pose:
                        with self._latest_pose_lock:
                            self._latest_pose = pose
                    loads = _safe_sync_read_robot(robot, "Present_Load")
                    voltages = _safe_sync_read_robot(robot, "Present_Voltage")
                    self._store.record_sample(obs, loads=loads, voltages=voltages, status="live")
                except Exception as exc:
                    _disconnect_robot_safe(robot)
                    robot = None
                    self._port_free_event.set()
                    self._store.set_status("error", f"Ошибка чтения серв: {exc}")
                    self._wait_step(1.0)
                    continue

                self._wait_step(SERVO_POLL_INTERVAL_SEC)
        finally:
            _disconnect_robot_safe(robot)
            self._port_free_event.set()

    def _run_mock_loop(self) -> None:
        phase = 0.0
        while not self._stop_event.is_set():
            positions = {
                joint: round(35.0 * math.sin(phase + idx * 0.7), 2)
                for idx, joint in enumerate(SERVO_JOINTS)
            }
            loads = {
                joint: round(120.0 + 60.0 * abs(math.cos(phase + idx * 0.5)), 1)
                for idx, joint in enumerate(SERVO_JOINTS)
            }
            self._store.record_sample(positions, loads=loads, status="mock")
            phase += 0.16
            self._stop_event.wait(SERVO_POLL_INTERVAL_SEC)


class PolicyRunner:
    """Управляет инференсом ACT / SmolVLA через публичный Python API lerobot с живым видео и телеметрией."""

    def __init__(
        self,
        state: TelemetryState,
        wrist_cam: CameraWorker,
        overview_cam: CameraWorker,
        servo_monitor: ServoMonitor,
        stop_event: threading.Event,
        *,
        robot_port: str,
        robot_id: str,
        wrist_cam_idx: int,
        overview_cam_idx: int,
        fps: int,
        act_policy: str,
        smolvla_policy: str,
        policy_device: str,
        task: str,
        episode_time: int,
        num_read_retries: int = DEFAULT_NUM_READ_RETRIES,
        max_relative_target: float | None = None,
        home_pose: dict[str, float] | None = None,
        park_on_stop: bool = False,
    ) -> None:
        self._state = state
        self._wrist_cam = wrist_cam
        self._overview_cam = overview_cam
        self._servo_monitor = servo_monitor
        self._stop_event = stop_event
        self.robot_port = robot_port.strip()
        self.robot_id = robot_id.strip() or DEFAULT_ROBOT_ID
        self.wrist_cam_idx = wrist_cam_idx
        self.overview_cam_idx = overview_cam_idx
        self.fps = max(1, fps)
        self.act_policy = act_policy.strip()
        self.smolvla_policy = smolvla_policy.strip()
        self.policy_device = policy_device.strip() or DEFAULT_POLICY_DEVICE
        self.task = task.strip() or DEFAULT_TASK
        self.episode_time = max(1, episode_time)
        self.num_read_retries = max(0, int(num_read_retries))
        self.max_relative_target = max_relative_target
        self.park_on_stop = park_on_stop

        self._lock = threading.Lock()
        self._stop_requested = False
        self._worker_thread: threading.Thread | None = None
        self._api_lock = threading.Lock()
        self._api: _LeRobotAPI | None = None
        self._policy_cache: dict[tuple[str, str], tuple[Any, Any, Any, Any, Any]] = {}
        self._home_pose_lock = threading.Lock()
        self._home_pose: dict[str, float] | None = dict(home_pose) if home_pose else None

    def is_running(self) -> bool:
        """Возвращает True, если сейчас выполняется поток инференса."""
        with self._lock:
            return self._worker_thread is not None and self._worker_thread.is_alive()

    def resolve_policy_path(self, model_name: str) -> str:
        """Возвращает путь/repo_id политики для выбранного режима."""
        if model_name == "ACT":
            return self.act_policy
        if model_name == "SmolVLA":
            return self.smolvla_policy
        return ""

    def _get_api(self) -> _LeRobotAPI:
        with self._api_lock:
            if self._api is None:
                self._api = _LeRobotAPI()
            return self._api

    def _get_or_load_policy(self, api: _LeRobotAPI, policy_path: str) -> tuple[Any, Any, Any, Any, Any]:
        cache_key = (policy_path, self.policy_device)
        with self._api_lock:
            cached = self._policy_cache.get(cache_key)
        if cached is not None:
            return cached

        device = (
            api.get_safe_torch_device(self.policy_device)
            if api.get_safe_torch_device is not None
            else api.torch.device(self.policy_device)
        )
        policy_cfg = api.PreTrainedConfig.from_pretrained(policy_path)
        policy_cfg.device = str(device)
        policy_cfg.pretrained_path = policy_path
        policy_cls = api.get_policy_class(policy_cfg.type)
        policy = policy_cls.from_pretrained(policy_path, config=policy_cfg)
        policy.eval()

        pp_kwargs: dict[str, Any] = {
            "policy_cfg": policy_cfg,
            "pretrained_path": policy_path,
        }
        try:
            sig = inspect.signature(api.make_pre_post_processors)
            if "preprocessor_overrides" in sig.parameters:
                pp_kwargs["preprocessor_overrides"] = {
                    "device_processor": {"device": str(device)},
                }
        except (TypeError, ValueError):
            pass
        preprocessor, postprocessor = api.make_pre_post_processors(**pp_kwargs)

        bundle = (policy_cfg, policy, preprocessor, postprocessor, device)
        with self._api_lock:
            self._policy_cache[cache_key] = bundle
        return bundle

    def _enter_hardware_streaming_mode(self) -> None:
        self._servo_monitor.pause_for_inference(timeout=3.0)
        self._wrist_cam.set_external_mode(True)
        self._overview_cam.set_external_mode(True)
        self._wrist_cam.wait_released(timeout=2.0)
        self._overview_cam.wait_released(timeout=2.0)

    def _leave_hardware_streaming_mode(self) -> None:
        self._wrist_cam.set_external_mode(False)
        self._overview_cam.set_external_mode(False)
        self._servo_monitor.resume_after_inference()

    def _is_stop_requested(self) -> bool:
        with self._lock:
            return self._stop_requested or self._stop_event.is_set()

    def _capture_home_pose_if_needed(self, obs: dict[str, Any]) -> None:
        pose = _extract_joint_action_pose(obs)
        if not pose:
            return
        with self._home_pose_lock:
            if self._home_pose is None:
                self._home_pose = pose

    def _get_home_pose(self) -> dict[str, float] | None:
        with self._home_pose_lock:
            if self._home_pose is not None:
                return dict(self._home_pose)
        idle_pose = self._servo_monitor.latest_pose()
        return idle_pose if idle_pose else None

    def start_episode(self, model_name: str, attempt: int) -> tuple[bool, str]:
        """Запускает 1 эпизод инференса через Python API lerobot, если задан порт и политика."""
        if model_name == "IDLE":
            return False, "ручной таймер (выбрана модель IDLE)"

        policy_path = self.resolve_policy_path(model_name)
        if not policy_path:
            return False, f"политика для {model_name} не задана (ручной таймер)"
        if not self.robot_port:
            return False, "не указан --robot-port (ручной таймер без железа)"

        with self._lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return False, "инференс уже выполняется"
            self._stop_requested = False
            worker = threading.Thread(
                target=self._run_episode_worker,
                args=(model_name, policy_path, attempt),
                name=f"lerobot-api-{attempt}",
                daemon=True,
            )
            self._worker_thread = worker
            worker.start()

        return True, f"Старт {model_name} ({self.robot_port}, {self.policy_device})"

    def _run_episode_worker(self, model_name: str, policy_path: str, attempt: int) -> None:
        robot: Any = None
        hardware_taken = False
        error_text: str | None = None

        try:
            self._state.set_message(f"Попытка {attempt}: загрузка {model_name} ({policy_path})...")
            api = self._get_api()
            policy_cfg, policy, preprocessor, postprocessor, device = self._get_or_load_policy(
                api, policy_path
            )

            if self._is_stop_requested():
                return

            self._state.set_message(f"Попытка {attempt}: подключение {self.robot_port} и камер...")
            self._enter_hardware_streaming_mode()
            hardware_taken = True

            cameras = {
                "wrist": api.OpenCVCameraConfig(
                    index_or_path=self.wrist_cam_idx,
                    width=FRAME_WIDTH,
                    height=FRAME_HEIGHT,
                    fps=self.fps,
                    color_mode=api.ColorMode.RGB,
                ),
                "top": api.OpenCVCameraConfig(
                    index_or_path=self.overview_cam_idx,
                    width=FRAME_WIDTH,
                    height=FRAME_HEIGHT,
                    fps=self.fps,
                    color_mode=api.ColorMode.RGB,
                ),
            }
            robot_cfg = _build_so_follower_config(
                api.SOFollowerRobotConfig,
                port=self.robot_port,
                robot_id=self.robot_id,
                cameras=cameras,
                num_read_retries=self.num_read_retries,
                max_relative_target=self.max_relative_target,
                disable_torque_on_disconnect=True,
            )
            robot = api.SOFollower(robot_cfg)
            robot.connect(calibrate=False)

            action_features = api.hw_to_dataset_features(robot.action_features, "action")
            obs_features = api.hw_to_dataset_features(robot.observation_features, "observation")
            dataset_features = {**action_features, **obs_features}

            policy.reset()
            if hasattr(preprocessor, "reset"):
                preprocessor.reset()
            if hasattr(postprocessor, "reset"):
                postprocessor.reset()

            use_amp = bool(getattr(policy_cfg, "use_amp", False))
            robot_type = getattr(robot, "robot_type", None) or getattr(robot, "name", "so101_follower")
            dt = 1.0 / self.fps
            last_servo_push = 0.0
            last_diag_push = 0.0
            cached_loads: dict[str, float] = {}
            cached_volts: dict[str, float] = {}
            captured_home = False

            self._state.restart_timer()
            self._state.set_message(f"Попытка {attempt}/{MAX_ATTEMPTS}: инференс {model_name}")
            loop_start = time.monotonic()

            while not self._is_stop_requested() and (time.monotonic() - loop_start) < self.episode_time:
                t0 = time.perf_counter()
                obs = robot.get_observation()

                if not captured_home:
                    self._capture_home_pose_if_needed(obs)
                    captured_home = True

                wrist_frame = obs.get("wrist")
                if isinstance(wrist_frame, np.ndarray):
                    self._wrist_cam.submit_external_frame(wrist_frame, is_rgb=True)
                top_frame = obs.get("top")
                if isinstance(top_frame, np.ndarray):
                    self._overview_cam.submit_external_frame(top_frame, is_rgb=True)

                now = time.monotonic()
                if (now - last_servo_push) >= SERVO_POLL_INTERVAL_SEC:
                    if (now - last_diag_push) >= 0.45:
                        cached_loads = _safe_sync_read_robot(robot, "Present_Load")
                        cached_volts = _safe_sync_read_robot(robot, "Present_Voltage")
                        last_diag_push = now
                    self._servo_monitor.store.record_sample(
                        obs,
                        loads=cached_loads,
                        voltages=cached_volts,
                        status="live",
                    )
                    last_servo_push = now

                obs_frame = api.build_dataset_frame(dataset_features, obs, prefix=api.OBS_STR)
                action_values = api.predict_action(
                    observation=obs_frame,
                    policy=policy,
                    device=device,
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                    use_amp=use_amp,
                    task=self.task,
                    robot_type=robot_type,
                )
                robot_action = self._to_robot_action(api, action_values, dataset_features, robot)
                robot.send_action(robot_action)

                sleep_time = dt - (time.perf_counter() - t0)
                if sleep_time > 0.0:
                    api.precise_sleep(sleep_time)
        except Exception as exc:
            error_text = str(exc)
        finally:
            if robot is not None and self.park_on_stop:
                home_pose = self._get_home_pose()
                if home_pose:
                    try:
                        _smooth_move_robot(robot, home_pose, lambda: False)
                    except Exception:
                        pass
            _disconnect_robot_safe(robot)
            if hardware_taken:
                self._leave_hardware_streaming_mode()
            with self._lock:
                stop_requested = self._stop_requested
                if self._worker_thread is threading.current_thread():
                    self._worker_thread = None

        if stop_requested or self._stop_event.is_set():
            return

        self._state.freeze_elapsed()
        if error_text is None:
            self._state.set_message(
                f"Попытка {attempt}: {model_name} завершил эпизод — отметьте успех [+] или провал [-]"
            )
        else:
            self._state.set_message(f"Ошибка инференса {model_name}: {error_text[:140]}")

    @staticmethod
    def _to_robot_action(
        api: _LeRobotAPI,
        action_values: Any,
        dataset_features: dict[str, Any],
        robot: Any,
    ) -> dict[str, float]:
        if isinstance(action_values, dict):
            return action_values
        try:
            mapped = api.make_robot_action(action_values, dataset_features)
            if isinstance(mapped, dict):
                return mapped
        except Exception:
            pass
        flat = action_values.reshape(-1)
        return {key: float(flat[i].item()) for i, key in enumerate(robot.action_features)}

    def move_to_home(self) -> tuple[bool, str]:
        """Плавно переводит манипулятор в зафиксированную позу HOME."""
        if not self.robot_port:
            return False, "Робот в позе HOME (ручной режим)"
        home_pose = self._get_home_pose()
        if not home_pose:
            return False, "Робот в позе HOME (стартовая поза ещё не считана)"

        self.stop_episode()
        robot: Any = None
        self._servo_monitor.pause_for_inference(timeout=3.0)
        try:
            api = self._get_api()
            robot_cfg = _build_so_follower_config(
                api.SOFollowerRobotConfig,
                port=self.robot_port,
                robot_id=self.robot_id,
                num_read_retries=self.num_read_retries,
                max_relative_target=self.max_relative_target,
                disable_torque_on_disconnect=True,
            )
            robot = api.SOFollower(robot_cfg)
            robot.connect(calibrate=False)
            _smooth_move_robot(robot, home_pose, self._stop_event.is_set)
            obs = robot.get_observation()
            self._servo_monitor.store.record_sample(obs, status="live")
            return True, "Робот плавно переведён в позу HOME"
        except Exception as exc:
            return False, f"Ошибка перевода в HOME: {str(exc)[:120]}"
        finally:
            _disconnect_robot_safe(robot)
            self._servo_monitor.resume_after_inference()

    def stop_episode(self, wait_timeout: float | None = None) -> bool:
        """Останавливает активный цикл инференса и ждёт освобождения робота и камер."""
        if wait_timeout is None:
            wait_timeout = 8.0 if self.park_on_stop else 4.0
        with self._lock:
            worker = self._worker_thread
            self._stop_requested = True

        if worker is None or not worker.is_alive():
            return False

        if threading.current_thread() is not worker:
            worker.join(timeout=wait_timeout)
        return True


class StandController:
    """Единая точка управления стендом для FastAPI и консольного меню."""

    def __init__(
        self,
        state: TelemetryState,
        wrist_cam: CameraWorker,
        overview_cam: CameraWorker,
        runner: PolicyRunner,
    ) -> None:
        self.state = state
        self.wrist_cam = wrist_cam
        self.overview_cam = overview_cam
        self.runner = runner
        self._op_lock = threading.Lock()

    def select_model(self, model: str | None = None) -> str:
        with self._op_lock:
            if model is not None:
                return self.state.set_model(model)
            return self.state.cycle_model()

    def start(self) -> str:
        with self._op_lock:
            if self.runner.is_running():
                feedback = "Попытка уже выполняется — дождитесь завершения или нажмите Стоп [x]"
                self.state.set_message(feedback)
                return feedback
            allowed, reason = self.state.can_start_attempt()
            if not allowed:
                self.state.set_message(reason)
                return reason

            feedback = self.state.start_attempt()
            model_name = self.state.current_model()
            attempt = self.state.current_attempt()
            launched, detail = self.runner.start_episode(model_name, attempt)
            if launched:
                feedback = f"Попытка {attempt}/{MAX_ATTEMPTS}: {detail}"
                self.state.set_message(feedback)
            elif model_name != "IDLE":
                feedback = f"Попытка {attempt}/{MAX_ATTEMPTS}: {detail}"
                self.state.set_message(feedback)
            return feedback

    def result(self, success: bool) -> str:
        with self._op_lock:
            if self.runner.is_running():
                self.runner.stop_episode()
            return self.state.record_result(success=success)

    def home(self) -> str:
        with self._op_lock:
            if self.runner.is_running():
                self.runner.stop_episode()
            _moved, detail = self.runner.move_to_home()
            self.state.set_home()
            self.state.set_message(detail)
            return detail

    def stop(self) -> str:
        with self._op_lock:
            stopped_proc = self.runner.stop_episode()
            feedback = self.state.emergency_stop()
            if stopped_proc:
                feedback = "Экстренная остановка: инференс остановлен, камеры и телеметрия активны"
                self.state.set_message(feedback)
            return feedback

    def set_cameras(self, released: bool | None = None) -> tuple[bool, str]:
        with self._op_lock:
            if self.runner.is_running() and released is not True:
                return True, "Камеры заняты активным циклом инференса"
            is_rel, feedback = self.state.set_cameras_released(released)
            self.wrist_cam.set_released(is_rel)
            self.overview_cam.set_released(is_rel)
            return is_rel, feedback

    def reset(self) -> str:
        with self._op_lock:
            if self.runner.is_running():
                self.runner.stop_episode()
            return self.state.reset_series()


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


class ServoTelemetryRequest(BaseModel):
    """Внешнее обновление телеметрии сервоприводов (например, из Python-раннера)."""

    positions: dict[str, float]
    loads: dict[str, float] | None = None
    voltages: dict[str, float] | None = None
    status: str | None = "live"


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
    controller: StandController | None = None,
    servo_store: ServoTelemetryStore | None = None,
) -> FastAPI:
    """Создаёт FastAPI-приложение с CORS, телеметрией, управлением, MJPEG-стримами и статикой UI."""
    active_servo_store = servo_store if servo_store is not None else ServoTelemetryStore()
    if controller is None:
        noop_monitor = ServoMonitor(active_servo_store, stop_event, "", DEFAULT_ROBOT_ID, enabled=False)
        noop_runner = PolicyRunner(
            state,
            wrist_cam,
            overview_cam,
            noop_monitor,
            stop_event,
            robot_port="",
            robot_id=DEFAULT_ROBOT_ID,
            wrist_cam_idx=wrist_cam.index,
            overview_cam_idx=overview_cam.index,
            fps=30,
            act_policy=DEFAULT_ACT_POLICY,
            smolvla_policy="",
            policy_device=DEFAULT_POLICY_DEVICE,
            task=DEFAULT_TASK,
            episode_time=DEFAULT_EPISODE_TIME_SEC,
        )
        active_controller = StandController(state, wrist_cam, overview_cam, noop_runner)
    else:
        active_controller = controller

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

    @app.get("/servos")
    def get_servos() -> dict[str, Any]:
        return active_servo_store.snapshot()

    @app.post("/telemetry/servos")
    def post_servos(payload: ServoTelemetryRequest) -> dict[str, Any]:
        sample = active_servo_store.record_sample(
            payload.positions,
            loads=payload.loads,
            voltages=payload.voltages,
            status=payload.status,
        )
        return {"ok": True, "sample": sample}

    @app.post("/control/model")
    def control_model(payload: ModelControlRequest | None = Body(default=None)) -> dict[str, Any]:
        requested = None if payload is None else payload.model
        try:
            feedback = active_controller.select_model(requested)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _control_payload(feedback)

    @app.post("/control/start")
    def control_start() -> dict[str, Any]:
        return _control_payload(active_controller.start())

    @app.post("/control/result")
    def control_result(payload: ResultControlRequest) -> dict[str, Any]:
        return _control_payload(active_controller.result(success=payload.success))

    @app.post("/control/home")
    def control_home() -> dict[str, Any]:
        return _control_payload(active_controller.home())

    @app.post("/control/stop")
    def control_stop() -> dict[str, Any]:
        return _control_payload(active_controller.stop())

    @app.post("/control/cameras")
    def control_cameras(payload: CamerasControlRequest | None = Body(default=None)) -> dict[str, Any]:
        target_released = None if payload is None else payload.released
        _released, feedback = active_controller.set_cameras(target_released)
        return _control_payload(feedback)

    @app.post("/control/reset")
    def control_reset() -> dict[str, Any]:
        return _control_payload(active_controller.reset())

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


def _build_ui_url(host: str, port: int, page: str = "") -> str:
    """Возвращает локальный URL для открытия страницы UI в браузере."""
    browser_host = "localhost" if host in ("0.0.0.0", "::", "") else host
    base = f"http://{browser_host}:{port}"
    url = f"{base}/{page.lstrip('/')}"
    if port == 8000 and browser_host == "localhost":
        return url
    return f"{url}?api={base}"


def _build_startup_ui_urls(host: str, port: int) -> list[str]:
    """Возвращает список URL UI для открытия при запуске сервера."""
    urls = [_build_ui_url(host, port)]
    if (UI_DIR / "control.html").is_file():
        urls.append(_build_ui_url(host, port, "control.html"))
    return urls


def _print_console_menu(
    state: TelemetryState,
    wrist_cam: CameraWorker,
    overview_cam: CameraWorker,
    runner: PolicyRunner,
    host: str,
    port: int,
    last_feedback: str,
) -> None:
    snap = _build_status_snapshot(state, wrist_cam, overview_cam)
    cam_state = "ОСВОБОЖДЕНЫ (внешний процесс)" if state.cameras_released() else "ЗАХВАЧЕНЫ"
    robot_info = runner.robot_port if runner.robot_port else "не задан (ручной режим)"
    proc_info = "АКТИВЕН" if runner.is_running() else "ожидание"
    ui_info = f"UI: {_build_ui_url(host, port)}"
    if (UI_DIR / "control.html").is_file():
        ui_info += f" | Пульт: {_build_ui_url(host, port, 'control.html')}"

    print("\n" + "=" * 64)
    print(f"LeRobot SO-ARM101 Telemetry | {ui_info}")
    print(
        f"Модель: {snap['model']} | Статус: {snap['status']} | "
        f"Попытка: {snap['attempt']}/{snap['max_attempts']} | "
        f"Успехов: {snap['success_count']} | FPS: {snap['fps']}"
    )
    print(
        f"Камеры: {cam_state} | Порт руки: {robot_info} | "
        f"Нейронка: {proc_info} | Время: {snap['elapsed_sec']:.2f} с"
    )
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
    controller: StandController,
    stop_event: threading.Event,
    host: str,
    port: int,
) -> None:
    feedback = "Сервер телеметрии запущен"
    while not stop_event.is_set():
        _print_console_menu(
            controller.state,
            controller.wrist_cam,
            controller.overview_cam,
            controller.runner,
            host,
            port,
            feedback,
        )
        try:
            cmd = input("Команда > ").strip().lower()
        except EOFError:
            break

        if cmd == "1":
            feedback = controller.select_model()
        elif cmd == "s":
            feedback = controller.start()
        elif cmd == "+":
            feedback = controller.result(success=True)
        elif cmd == "-":
            feedback = controller.result(success=False)
        elif cmd == "h":
            feedback = controller.home()
        elif cmd == "x":
            feedback = controller.stop()
        elif cmd == "c":
            _released, feedback = controller.set_cameras(None)
        elif cmd == "r":
            feedback = controller.reset()
        elif cmd == "q":
            print("Завершение работы...")
            break
        elif cmd == "":
            feedback = ""
        else:
            feedback = f"Неизвестная команда: {cmd!r}"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Сервер телеметрии и раннер попыток для LeRobot SO-ARM101",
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
        default=int(os.getenv("LEROBOT_WRIST_CAM", str(DEFAULT_WRIST_CAM))),
        help=f"Индекс камеры на клешне (по умолчанию {DEFAULT_WRIST_CAM})",
    )
    parser.add_argument(
        "--overview-cam",
        type=int,
        default=int(os.getenv("LEROBOT_OVERVIEW_CAM", str(DEFAULT_OVERVIEW_CAM))),
        help=f"Индекс внешней обзорной камеры (по умолчанию {DEFAULT_OVERVIEW_CAM})",
    )
    parser.add_argument(
        "--model",
        default="IDLE",
        help="Начальная модель: IDLE, SmolVLA или ACT (по умолчанию IDLE)",
    )
    parser.add_argument(
        "--robot-port",
        default=os.getenv("LEROBOT_PORT", ""),
        help="COM-порт ведомой руки SO-101, напр. COM6 (если не задан — ручной режим)",
    )
    parser.add_argument(
        "--robot-id",
        default=os.getenv("LEROBOT_ROBOT_ID", DEFAULT_ROBOT_ID),
        help=f"ID калибровки руки (по умолчанию {DEFAULT_ROBOT_ID})",
    )
    parser.add_argument(
        "--act-policy",
        default=os.getenv("LEROBOT_ACT_POLICY", DEFAULT_ACT_POLICY),
        help=f"Путь или HF repo_id политики ACT (по умолчанию {DEFAULT_ACT_POLICY})",
    )
    parser.add_argument(
        "--smolvla-policy",
        default=os.getenv("LEROBOT_SMOLVLA_POLICY", ""),
        help="Путь или HF repo_id политики SmolVLA",
    )
    parser.add_argument(
        "--policy-device",
        default=os.getenv("LEROBOT_POLICY_DEVICE", DEFAULT_POLICY_DEVICE),
        help=f"Устройство инференса: cpu или cuda (по умолчанию {DEFAULT_POLICY_DEVICE})",
    )
    parser.add_argument(
        "--task",
        default=os.getenv("LEROBOT_TASK", DEFAULT_TASK),
        help="Текстовое описание задачи для политики",
    )
    parser.add_argument(
        "--episode-time",
        type=int,
        default=int(os.getenv("LEROBOT_EPISODE_TIME", str(DEFAULT_EPISODE_TIME_SEC))),
        help=f"Длительность одной попытки в секундах (по умолчанию {DEFAULT_EPISODE_TIME_SEC})",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=int(os.getenv("LEROBOT_FPS", "30")),
        help="FPS цикла инференса и камер (по умолчанию 30)",
    )
    parser.add_argument(
        "--num-read-retries",
        type=int,
        default=int(os.getenv("LEROBOT_NUM_READ_RETRIES", str(DEFAULT_NUM_READ_RETRIES))),
        help=f"Число повторов чтения серв STS3215 (по умолчанию {DEFAULT_NUM_READ_RETRIES})",
    )
    parser.add_argument(
        "--max-relative-target",
        type=float,
        default=None,
        help="Ограничение шага по суставу за 1 тик в градусах (опционально)",
    )
    parser.add_argument(
        "--home-pose",
        default=os.getenv("LEROBOT_HOME_POSE", ""),
        help="Поза HOME: 6 углов в градусах через запятую или JSON-объект",
    )
    parser.add_argument(
        "--park-on-stop",
        action="store_true",
        help="Плавно возвращать руку в позу HOME при завершении/остановке эпизода",
    )
    parser.add_argument(
        "--keep-torque-idle",
        action="store_true",
        help="Не отключать момент сервоприводов в режиме простоя",
    )
    parser.add_argument(
        "--no-servo-poll",
        action="store_true",
        help="Отключить фоновый опрос углов серв через SOFollower в простое",
    )
    parser.add_argument(
        "--mock-servos",
        action="store_true",
        help="Генерировать тестовые графики серв без подключённого робота",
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
    urls: list[str],
) -> None:
    """Дожидается старта uvicorn (до 3 с) и открывает страницы UI в браузере."""
    deadline = time.monotonic() + 3.0
    while not server.started and server_thread.is_alive() and not stop_event.is_set():
        if time.monotonic() >= deadline:
            return
        time.sleep(0.05)
    if not server.started or stop_event.is_set():
        return
    for idx, url in enumerate(urls):
        if stop_event.is_set():
            break
        if idx == 0:
            webbrowser.open(url)
        else:
            time.sleep(0.25)
            webbrowser.open_new_tab(url)


def main() -> None:
    """Точка входа: запускает камеры, мониторинг серв, FastAPI и консольное меню."""
    args = _parse_args()
    stop_event = threading.Event()
    state = TelemetryState()
    try:
        state.set_model(args.model)
    except ValueError as exc:
        print(f"Ошибка параметра --model: {exc}")
        sys.exit(2)

    try:
        home_pose = _parse_home_pose_arg(args.home_pose)
    except (ValueError, json.JSONDecodeError) as exc:
        print(f"Ошибка параметра --home-pose: {exc}")
        sys.exit(2)

    wrist_cam = CameraWorker("WRIST CAM", args.wrist_cam, stop_event)
    overview_cam = CameraWorker("OVERVIEW CAM", args.overview_cam, stop_event)
    servo_store = ServoTelemetryStore()
    servo_monitor = ServoMonitor(
        servo_store,
        stop_event,
        robot_port=args.robot_port,
        robot_id=args.robot_id,
        mock_servos=args.mock_servos,
        enabled=not args.no_servo_poll,
        num_read_retries=args.num_read_retries,
        disable_torque_on_idle=not args.keep_torque_idle,
    )
    runner = PolicyRunner(
        state,
        wrist_cam,
        overview_cam,
        servo_monitor,
        stop_event,
        robot_port=args.robot_port,
        robot_id=args.robot_id,
        wrist_cam_idx=args.wrist_cam,
        overview_cam_idx=args.overview_cam,
        fps=args.fps,
        act_policy=args.act_policy,
        smolvla_policy=args.smolvla_policy,
        policy_device=args.policy_device,
        task=args.task,
        episode_time=args.episode_time,
        num_read_retries=args.num_read_retries,
        max_relative_target=args.max_relative_target,
        home_pose=home_pose,
        park_on_stop=args.park_on_stop,
    )
    controller = StandController(state, wrist_cam, overview_cam, runner)

    app = create_app(
        state,
        wrist_cam,
        overview_cam,
        stop_event,
        controller=controller,
        servo_store=servo_store,
    )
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
        servo_monitor.start()
        server_thread.start()
        if UI_DIR.is_dir() and not args.no_browser:
            _open_ui_when_ready(
                server,
                server_thread,
                stop_event,
                _build_startup_ui_urls(args.host, args.port),
            )
        _run_console(controller, stop_event, args.host, args.port)
    except KeyboardInterrupt:
        print("\nПолучен сигнал прерывания (Ctrl+C). Остановка...")
    finally:
        stop_event.set()
        runner.stop_episode()
        servo_monitor.stop(timeout=2.0)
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
