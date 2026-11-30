"""Per-step operation logger, 100-task retention, and deterministic replayer (Section 7)."""
from __future__ import annotations

import datetime as dt
import json
import queue
import shutil
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np


class TaskLogger:
    """Writes per-step JSON records and PNG screenshots (async background disk writer for full-res frames)."""

    def __init__(self, base_dir: str | Path, task_id: str, *, max_tasks: int = 100) -> None:
        self.base_dir = Path(base_dir)
        self.task_id = task_id
        self.max_tasks = max_tasks
        folder = task_id if str(task_id).startswith("task_") else f"task_{task_id}"
        self.task_dir = self.base_dir / folder
        self.task_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.task_dir / "steps.jsonl"
        self.log_path.write_text("", encoding="utf-8")
        self._shot_q: queue.Queue[tuple[Path, np.ndarray] | None] = queue.Queue(maxsize=32)
        self._shot_thread: threading.Thread | None = None
        self._prune_old_tasks()

    def _ensure_writer(self) -> None:
        if self._shot_thread is not None and self._shot_thread.is_alive():
            return

        def _worker() -> None:
            while True:
                item = self._shot_q.get()
                try:
                    if item is None:
                        return
                    path, img = item
                    cv2.imwrite(str(path), img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                except Exception:  # noqa: BLE001
                    pass
                finally:
                    self._shot_q.task_done()

        self._shot_thread = threading.Thread(target=_worker, daemon=True)
        self._shot_thread.start()

    def flush(self, timeout_s: float = 3.0) -> None:
        """Wait for any pending background screenshot writes to finish."""
        if self._shot_thread is None:
            return
        deadline = dt.datetime.now().timestamp() + max(0.2, float(timeout_s))
        while self._shot_q.unfinished_tasks > 0 and dt.datetime.now().timestamp() < deadline:
            threading.Event().wait(0.02)

    def close(self) -> None:
        if self._shot_thread is not None and self._shot_thread.is_alive():
            self.flush()
            try:
                self._shot_q.put_nowait(None)
                self._shot_thread.join(timeout=1.0)
            except Exception:  # noqa: BLE001
                pass
        self._shot_thread = None

    def _prune_old_tasks(self) -> None:
        if self.max_tasks <= 0 or not self.base_dir.exists():
            return
        dirs = [p for p in self.base_dir.iterdir() if p.is_dir() and p.name.startswith("task_") and p != self.task_dir]
        dirs.sort(key=lambda p: p.stat().st_mtime_ns)
        excess = len(dirs) + 1 - self.max_tasks
        for old in dirs[:max(0, excess)]:
            shutil.rmtree(old, ignore_errors=True)

    def log_step(
        self,
        *,
        step: int,
        action: dict[str, Any],
        opencv_observation: str,
        verification: str,
        latency_ms: int,
        screenshot: np.ndarray | None = None,
        timings: dict[str, float] | None = None,
        input_events: list[str] | None = None,
        learning: list[str] | None = None,
    ) -> dict[str, Any]:
        shot_rel = ""
        if screenshot is not None and isinstance(screenshot, np.ndarray) and screenshot.size > 0:
            shot_path = self.task_dir / f"step_{step}.png"
            # Small synthetic frames (<100k px, e.g. unit tests) write sync (<1ms);
            # full desktop frames offload to async background thread (~0ms on critical path).
            if screenshot.shape[0] * screenshot.shape[1] <= 100_000:
                cv2.imwrite(str(shot_path), screenshot)
            else:
                self._ensure_writer()
                try:
                    self._shot_q.put_nowait((shot_path, screenshot.copy()))
                except queue.Full:
                    cv2.imwrite(str(shot_path), screenshot, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            shot_rel = shot_path.relative_to(self.base_dir.parent).as_posix() if self.base_dir.parent in shot_path.parents else str(shot_path)
        entry: dict[str, Any] = {
            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds"),
            "step": step,
            "action": action,
            "opencv_observation": opencv_observation,
            "verification": verification,
            "screenshot": shot_rel,
            "latency_ms": int(latency_ms),
        }
        if timings:
            entry["timings"] = timings
        if input_events:
            entry["input_events"] = list(input_events)
        if learning:
            entry["learning"] = list(learning)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry


class TaskReplayer:
    """Loads recorded task logs for deterministic replay and failure diagnosis."""

    def __init__(self, task_dir: str | Path) -> None:
        self.task_dir = Path(task_dir)
        self.log_path = self.task_dir / "steps.jsonl"

    def load_steps(self) -> list[dict[str, Any]]:
        if not self.log_path.exists():
            return []
        return [
            json.loads(line)
            for line in self.log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def failure_point(self) -> dict[str, Any] | None:
        """Locate the first failed/escalated step and its screenshot."""
        for step in self.load_steps():
            if step.get("verification") != "passed":
                return step
        return None

    def replay(self, runner_fn) -> list[dict[str, Any]]:
        """Replay each recorded action through a deterministic runner/verifier callback."""
        results = []
        for entry in self.load_steps():
            res = runner_fn(entry["action"], entry)
            results.append({"step": entry["step"], "recorded": entry["verification"], "replayed": res})
        return results
