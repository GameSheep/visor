"""Write-Ahead-Log (WAL) task checkpointing inspired by uiu-agent/task_checkpoint.py."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class CheckpointEntry:
    task_id: str
    goal: str
    step_index: int
    action_name: str
    action_args: dict[str, Any]
    status: str  # "started" | "completed" | "failed" | "rolled_back"
    timestamp: float
    observation: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


class TaskCheckpointer:
    """Persists step start/finish boundaries to JSONL WAL for crash recovery."""

    def __init__(self, checkpoint_dir: str | Path) -> None:
        self.directory = Path(checkpoint_dir)
        self.directory.mkdir(parents=True, exist_ok=True)

    def file_for(self, task_id: str) -> Path:
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in task_id)
        return self.directory / f"{safe}.jsonl"

    def append(self, entry: CheckpointEntry) -> None:
        with self.file_for(entry.task_id).open("a", encoding="utf-8") as fh:
            fh.write(entry.to_json() + "\n")

    def record_start(
        self,
        task_id: str,
        goal: str,
        step_index: int,
        action_name: str,
        action_args: dict[str, Any],
    ) -> CheckpointEntry:
        entry = CheckpointEntry(
            task_id=task_id,
            goal=goal,
            step_index=step_index,
            action_name=action_name,
            action_args=action_args,
            status="started",
            timestamp=time.time(),
        )
        self.append(entry)
        return entry

    def record_finish(
        self,
        task_id: str,
        goal: str,
        step_index: int,
        action_name: str,
        action_args: dict[str, Any],
        *,
        status: str = "completed",
        observation: str = "",
    ) -> CheckpointEntry:
        entry = CheckpointEntry(
            task_id=task_id,
            goal=goal,
            step_index=step_index,
            action_name=action_name,
            action_args=action_args,
            status=status,
            timestamp=time.time(),
            observation=observation[:500],
        )
        self.append(entry)
        return entry

    def load(self, task_id: str) -> list[CheckpointEntry]:
        path = self.file_for(task_id)
        if not path.exists():
            return []
        out: list[CheckpointEntry] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                out.append(CheckpointEntry(**json.loads(line)))
            except Exception:
                continue
        return out

    def resume_summary(self, task_id: str) -> dict[str, Any]:
        """Return completed steps and any in-flight step that crashed before finishing."""
        entries = self.load(task_id)
        if not entries:
            return {"found": False, "completed_steps": [], "in_flight": None}
        by_step: dict[int, CheckpointEntry] = {}
        for e in entries:
            by_step[e.step_index] = e
        completed = [e for e in by_step.values() if e.status == "completed"]
        in_flight = next((e for e in by_step.values() if e.status == "started"), None)
        return {
            "found": True,
            "goal": entries[0].goal,
            "completed_steps": sorted(completed, key=lambda e: e.step_index),
            "in_flight": in_flight,
        }
