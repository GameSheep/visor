"""Cross-application shared TaskBlackboard.

Adapted from Microsoft UFO (`ufo/agents/memory/blackboard.py`) and Agent-S3 (`aci.notes` +
`last_code_agent_result`):
- Prevents context loss when switching across applications (e.g. Chrome -> Notepad++,
  CodeAgent -> GUI verification, Explorer -> Excel).
- Stores pinned extracted notes, CodeAgentSession reports, verified disk artifacts,
  WindowsWorld-style process checkpoints, and TrajectoryReflector verdicts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import threading
from typing import Any


@dataclass
class TaskBlackboard:
    """Thread-safe shared structured working memory persisted across every step & app switch."""

    goal: str = ""
    notes: list[dict[str, str]] = field(default_factory=list)
    code_reports: list[dict[str, Any]] = field(default_factory=list)
    artifacts: list[str] = field(default_factory=list)
    checkpoints: list[str] = field(default_factory=list)
    reflections: list[dict[str, str]] = field(default_factory=list)
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)

    def add_note(self, source: str, content: str, *, max_len: int = 1800) -> None:
        text = str(content or "").strip()
        if not text or text in ("未读取到前景内容", "无"):
            return
        trimmed = text[:max_len]
        with self._lock:
            if self.notes and self.notes[-1]["source"] == source and self.notes[-1]["content"] == trimmed:
                return
            self.notes.append({"source": str(source or "step")[:40], "content": trimmed})
            if len(self.notes) > 6:
                self.notes = self.notes[-6:]

    def add_code_report(self, report: dict[str, Any]) -> None:
        if not isinstance(report, dict):
            return
        with self._lock:
            self.code_reports.append(dict(report))
            if len(self.code_reports) > 4:
                self.code_reports = self.code_reports[-4:]
            for art in report.get("artifacts") or []:
                self.add_artifact(str(art))

    def add_artifact(self, path: str) -> None:
        p = str(path or "").strip()
        with self._lock:
            if p and p not in self.artifacts:
                self.artifacts.append(p)

    def add_checkpoint(self, milestone: str) -> None:
        m = str(milestone or "").strip()
        with self._lock:
            if m and m not in self.checkpoints:
                self.checkpoints.append(m[:100])
                if len(self.checkpoints) > 12:
                    self.checkpoints = self.checkpoints[-12:]

    def add_reflection(self, verdict: str, message: str) -> None:
        msg = str(message or "").strip()
        if not msg:
            return
        with self._lock:
            self.reflections.append({"verdict": str(verdict or "ON_TRACK"), "message": msg[:260]})
            if len(self.reflections) > 5:
                self.reflections = self.reflections[-5:]

    def latest_reflection(self) -> dict[str, str] | None:
        with self._lock:
            return dict(self.reflections[-1]) if self.reflections else None

    def has_verified_code_done(self) -> bool:
        with self._lock:
            return any(str(r.get("completion_reason") or "").upper() == "DONE" for r in self.code_reports)

    def format_for_prompt(self, *, max_chars: int = 2000) -> str:
        """Render concise cross-app state summary for `build_decision_context()`."""
        with self._lock:
            sections: list[str] = []
            if self.checkpoints:
                sections.append("已完成检查点: " + " → ".join(self.checkpoints[-6:]))
            if self.artifacts:
                sections.append("已验证产物文件: " + " | ".join(self.artifacts[-5:]))
            if self.code_reports:
                last_cr = self.code_reports[-1]
                cr_lines = [
                    f"CodeAgent 报告 [{last_cr.get('completion_reason', '?')}, {last_cr.get('steps_executed', 0)}/{last_cr.get('budget', 0)}步]: "
                    f"{str(last_cr.get('summary') or '')[:320]}"
                ]
                tail = str(last_cr.get("stdout_tail") or "").strip()
                if tail:
                    cr_lines.append("最新代码输出:\n" + tail[:500])
                sections.append("\n".join(cr_lines))
            if self.notes:
                note_lines = [f"- [{n['source']}] {n['content'][:520]}" for n in self.notes[-3:]]
                sections.append("跨应用暂存信息（切窗不丢失）:\n" + "\n".join(note_lines))
            if self.reflections:
                r = self.reflections[-1]
                if r["verdict"] != "ON_TRACK":
                    sections.append(f"轨迹反思 [{r['verdict']}]: {r['message']}")
            return "\n".join(sections)[:max_chars]

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "goal": self.goal,
                "checkpoints": list(self.checkpoints),
                "artifacts": list(self.artifacts),
                "notes_count": len(self.notes),
                "code_reports_count": len(self.code_reports),
                "latest_reflection": self.latest_reflection(),
            }
