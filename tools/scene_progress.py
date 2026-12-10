"""Thread-safe console progress and rough, locally learned scene-generation timings."""
from __future__ import annotations

import math
import re
import threading
import time


DEFAULT_STAGES = (("Preparing", 2.0), ("Predicting 3D scene", 180.0),
                  ("Converting splats", 15.0), ("Building scene", 15.0),
                  ("Finalizing scene", 3.0))
CUSTOM_STAGES = (("Preparing", 2.0), ("Custom pipeline", 180.0), ("Finalizing scene", 3.0))
_TIMINGS: dict[str, float] = {}
_TIMINGS_LOCK = threading.Lock()
_CONSOLE_LOCK = threading.Lock()


def _duration(seconds: float) -> str:
    seconds = max(0, math.ceil(seconds))
    if seconds < 60:
        return f"{seconds}s"
    minutes, seconds = divmod(seconds, 60)
    return f"{minutes}m {seconds:02d}s"


def _console_text(value: str) -> str:
    return re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", value)


class SceneProgress:
    INTERVAL_SECONDS = 5.0

    def __init__(self, sid: str, title: str, *, custom: bool = False,
                 fill_occlusions: bool = False, fill_mode: str = "inpaint"):
        self.label = _console_text(f"{sid} | {title}")
        stages = list(CUSTOM_STAGES if custom else DEFAULT_STAGES)
        if fill_occlusions and not custom:
            if fill_mode == "extend":
                fill_index = next(i for i, (name, _) in enumerate(stages)
                                  if name == "Converting splats") + 1
                stages.insert(fill_index, ("Filling occlusions", 10.0))
            else:
                fill_index = next(i for i, (name, _) in enumerate(stages)
                                  if name == "Predicting 3D scene") + 1
                stages.insert(fill_index, ("Filling occlusions", 60.0))
        with _TIMINGS_LOCK:
            self.stages = [(name, _TIMINGS.get(name, estimate)) for name, estimate in stages]
        self.index = 0
        self.started = self.stage_started = time.monotonic()
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)

    def start(self) -> None:
        self._emit()
        self.thread.start()

    def _heartbeat(self) -> None:
        while not self.stopped.wait(self.INTERVAL_SECONDS):
            self._emit()

    def _record_stage(self, now: float) -> None:
        name = self.stages[self.index][0]
        elapsed = max(0.1, now - self.stage_started)
        with _TIMINGS_LOCK:
            previous = _TIMINGS.get(name, elapsed)
            _TIMINGS[name] = 0.7 * previous + 0.3 * elapsed

    def stage(self, name: str) -> None:
        with self.lock:
            index = next(i for i, (label, _) in enumerate(self.stages) if label == name)
            if index == self.index:
                return
            now = time.monotonic()
            self._record_stage(now)
            self.index = index
            self.stage_started = now
        self._emit()

    def snapshot(self) -> dict[str, object]:
        """Current stage, rough percent, and ETA for UI polling without emitting console output."""
        with self.lock:
            now = time.monotonic()
            name, estimate = self.stages[self.index]
            elapsed = now - self.stage_started
            completed = sum(seconds for _, seconds in self.stages[:self.index])
            total = sum(seconds for _, seconds in self.stages)
            fraction = (completed + estimate * min(elapsed / estimate, 0.95)) / total
            percent = min(99, int(100 * fraction))
            eta = None
            if elapsed < estimate:
                remaining = estimate - elapsed + sum(seconds for _, seconds in self.stages[self.index + 1:])
                eta = max(0, math.ceil(remaining))
            return {
                "stage": name,
                "percent": percent,
                "eta": eta,
                "elapsed": max(0, int(now - self.started)),
            }

    def _emit(self, *, success: bool | None = None, detail: str = "") -> None:
        with self.lock:
            now = time.monotonic()
            name, estimate = self.stages[self.index]
            elapsed = now - self.stage_started
            completed = sum(seconds for _, seconds in self.stages[:self.index])
            total = sum(seconds for _, seconds in self.stages)
            # The subprocesses expose no common progress API; never imply completion early.
            fraction = (completed + estimate * min(elapsed / estimate, 0.95)) / total
            percent = 100 if success else min(99, int(100 * fraction))
            filled = percent // 5
            bar = "#" * filled + "-" * (20 - filled)
            if success is None:
                if elapsed >= estimate:
                    status = f"{name} | ETA unknown (estimate exceeded)"
                else:
                    remaining = estimate - elapsed
                    remaining += sum(seconds for _, seconds in self.stages[self.index + 1:])
                    status = f"{name} | ETA ~{_duration(remaining)}"
            else:
                status = "done" if success else f"FAILED | {_console_text(detail)}"
            line = (f"[scene {self.label}] [{bar}] {percent:3d}% | {status}"
                    f" | elapsed {_duration(now - self.started)}")
            with _CONSOLE_LOCK:
                print(line, flush=True)

    def finish(self, success: bool, detail: str = "") -> None:
        self.stopped.set()
        if self.thread.ident is not None:
            self.thread.join()
        if success:
            with self.lock:
                self._record_stage(time.monotonic())
        self._emit(success=success, detail=detail)
