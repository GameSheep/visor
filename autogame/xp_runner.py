"""Background XP Training & Autonomous Loop Engine (`XPJobManager`).

Eliminates manual PowerShell/CMD invocation for experience farming:
- Runs experience-accumulation jobs cleanly on a serialized background worker
  so desktop tasks never conflict over mouse/keyboard input.
- Exposes live progress, streaming log tail, before/after XP delta, and safe
  cancellation to BOTH the web Living Neural Workbench (`http://127.0.0.1:8765/`)
  AND external AI/HTTP callers (`/api/xp/*`) for closed-loop automated testing.
"""
from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import paths
from .atomic import atomic_write_json, load_json_tolerant
from .game_guides import read_guides, save_guide
from .human_teaching import HumanKnowledgeHub, default_knowledge_root

ROOT = Path(__file__).resolve().parent.parent


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _compute_xp(root: Path, hub: HumanKnowledgeHub) -> dict[str, Any]:
    from tools.xp import compute_xp_report

    return compute_xp_report(root, hub)


@dataclass
class XPJob:
    id: str
    kind: str  # learn_web | run_goal | run_batch | study_video | evolve | pack
    title: str
    status: str = "queued"  # queued | running | done | failed | stopped
    params: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=_now)
    started_at: str = ""
    finished_at: str = ""
    progress: float = 0.0
    xp_before: int = 0
    xp_after: int = 0
    xp_delta: int = 0
    level_after: int = 1
    result: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    logs: list[str] = field(default_factory=list)

    def to_dict(self, *, log_tail: int = 80) -> dict[str, Any]:
        d = asdict(self)
        d["logs"] = self.logs[-max(1, int(log_tail)) :]
        return d


class XPJobManager:
    """Thread-safe serialized background trainer backing `/api/xp/*` endpoints."""

    def __init__(
        self,
        cfg: Any,
        *,
        hub_factory: Callable[[], HumanKnowledgeHub] | None = None,
        skill_lib_fn: Callable[[], Any] | None = None,
        web_fetcher: Callable[[str], str] | None = None,
    ) -> None:
        self.cfg = cfg
        self._hub_factory = hub_factory or (lambda: HumanKnowledgeHub(cfg=self.cfg))
        self._skill_lib_fn = skill_lib_fn
        self._web_fetcher = web_fetcher
        self._lock = threading.Lock()
        self._jobs: dict[str, XPJob] = {}
        self._order: list[str] = []
        self._q: queue.Queue[str] = queue.Queue()
        self._active_job_id: str = ""
        self._cancel_ev = threading.Event()
        self._active_proc: subprocess.Popen[str] | None = None
        self._worker: threading.Thread | None = None
        self._load_history()

    def _root(self) -> Path:
        root = default_knowledge_root(self.cfg)
        root.mkdir(parents=True, exist_ok=True)
        return root

    def _history_path(self) -> Path:
        return self._root() / "xp_jobs.json"

    def latest_pack_path(self) -> Path:
        return self._root() / "j1900_brain_pack.tar.gz"

    def _load_history(self) -> None:
        raw = load_json_tolerant(self._history_path(), default=[])
        if not isinstance(raw, list):
            return
        for item in raw[-30:]:
            if not isinstance(item, dict) or not item.get("id"):
                continue
            try:
                job = XPJob(
                    id=str(item["id"]),
                    kind=str(item.get("kind") or "evolve"),
                    title=str(item.get("title") or ""),
                    status="stopped" if item.get("status") in ("queued", "running") else str(item.get("status") or "done"),
                    params=dict(item.get("params") or {}),
                    created_at=str(item.get("created_at") or ""),
                    started_at=str(item.get("started_at") or ""),
                    finished_at=str(item.get("finished_at") or ""),
                    progress=float(item.get("progress") or 0.0),
                    xp_before=int(item.get("xp_before") or 0),
                    xp_after=int(item.get("xp_after") or 0),
                    xp_delta=int(item.get("xp_delta") or 0),
                    level_after=int(item.get("level_after") or 1),
                    result=dict(item.get("result") or {}),
                    error=str(item.get("error") or ""),
                    logs=list(item.get("logs") or [])[-40:],
                )
                self._jobs[job.id] = job
                self._order.append(job.id)
            except Exception:  # noqa: BLE001
                continue

    def _persist(self) -> None:
        with self._lock:
            rows = [self._jobs[jid].to_dict(log_tail=40) for jid in self._order[-30:] if jid in self._jobs]
        try:
            atomic_write_json(self._history_path(), rows)
        except OSError:
            pass

    def _ensure_worker(self) -> None:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._worker = threading.Thread(target=self._loop, name="xp-job-worker", daemon=True)
            self._worker.start()

    def _log(self, job: XPJob, line: str) -> None:
        clean = str(line or "").rstrip()
        if not clean:
            return
        stamp = time.strftime("%H:%M:%S")
        with self._lock:
            job.logs.append(f"[{stamp}] {clean}")
            if len(job.logs) > 150:
                job.logs = job.logs[-150:]

    # ------------------------------------------------------------------ Public API

    def submit(self, kind: str, params: dict[str, Any] | None = None) -> XPJob:
        k = str(kind or "").strip().lower()
        p = dict(params or {})
        if k not in ("learn_web", "run_goal", "run_batch", "study_video", "stk_race", "evolve", "pack"):
            raise ValueError(f"不支持的修炼任务类型：{k}")

        title = self._make_title(k, p)
        job = XPJob(id=f"xp_{uuid.uuid4().hex[:8]}", kind=k, title=title, params=p)
        with self._lock:
            self._jobs[job.id] = job
            self._order.append(job.id)
            if len(self._order) > 50:
                old = self._order.pop(0)
                self._jobs.pop(old, None)
        self._persist()
        self._ensure_worker()
        self._q.put(job.id)
        return job

    def _make_title(self, kind: str, p: dict[str, Any]) -> str:
        if kind == "learn_web":
            return f"联网学习「{str(p.get('game') or p.get('topic') or '通用')[:24]}」攻略"
        if kind == "run_goal":
            r = max(1, min(5, int(p.get("rounds") or 1)))
            return f"实跑任务 ({r}轮)：{str(p.get('goal') or '')[:32]}"
        if kind == "run_batch":
            r = max(1, min(5, int(p.get("rounds") or 1)))
            if p.get("tasks"):
                return f"批量基准任务 [{p['tasks']}] ({r}轮)"
            goals = p.get("goals") or []
            return f"批量修炼 {len(goals)} 项任务 ({r}轮)"
        if kind == "study_video":
            return f"离线录像学习「{str(p.get('game') or Path(str(p.get('video_path') or 'video')).stem)[:24]}」"
        if kind == "stk_race":
            tr = str(p.get("track") or "olivermath")
            r = max(1, min(10, int(p.get("rounds") or 3)))
            return f"SuperTuxKart 赛道 {tr} 自动进化 ({r}轮)"
        if kind == "pack":
            return "打包 J1900 便携大脑包" + (" (纯HID)" if p.get("hid_only") else "")
        return "离线复盘与三层记忆整理"

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.to_dict(log_tail=120) if job else None

    def status_snapshot(self, *, limit: int = 12) -> dict[str, Any]:
        hub = self._hub_factory()
        xp_rep = _compute_xp(hub.root_dir, hub)
        with self._lock:
            active = self._jobs.get(self._active_job_id)
            active_dict = active.to_dict(log_tail=60) if (active and active.status in ("queued", "running")) else None
            recent = [
                self._jobs[jid].to_dict(log_tail=20)
                for jid in reversed(self._order[-max(1, int(limit)) :])
                if jid in self._jobs
            ]
        pack_p = self.latest_pack_path()
        pack_info = {
            "exists": pack_p.exists(),
            "filename": pack_p.name,
            "size_kb": round(pack_p.stat().st_size / 1024.0, 1) if pack_p.exists() else 0.0,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(pack_p.stat().st_mtime)) if pack_p.exists() else "",
        }
        return {
            "ok": True,
            "xp": xp_rep,
            "active_job": active_dict,
            "jobs": recent,
            "latest_pack": pack_info,
        }

    def stop(self, job_id: str = "") -> dict[str, Any]:
        with self._lock:
            target_id = job_id or self._active_job_id
            job = self._jobs.get(target_id) if target_id else None
            if job is None:
                return {"ok": False, "message": "当前没有运行中的修炼任务"}
            if job.status == "queued":
                job.status = "stopped"
                job.finished_at = _now()
                self._persist()
                return {"ok": True, "stopped": job.id, "message": f"已取消排队任务 {job.title}"}
            if job.status != "running":
                return {"ok": False, "message": f"任务已结束（{job.status}）"}
            self._cancel_ev.set()
            proc = self._active_proc
        if proc is not None:
            try:
                proc.terminate()
            except Exception:  # noqa: BLE001
                pass
        return {"ok": True, "stopped": target_id, "message": f"正在停止任务 {job.title}"}

    # ------------------------------------------------------------------ Background Worker

    def _loop(self) -> None:
        while True:
            jid = self._q.get()
            with self._lock:
                job = self._jobs.get(jid)
                if job is None or job.status != "queued":
                    continue
                self._active_job_id = jid
                self._cancel_ev.clear()
                job.status = "running"
                job.started_at = _now()
                job.progress = 0.05
            self._persist()

            hub = self._hub_factory()
            before_rep = _compute_xp(hub.root_dir, hub)
            job.xp_before = int(before_rep["xp"])
            try:
                if job.kind == "learn_web":
                    res = self._do_learn_web(job, hub)
                elif job.kind == "run_goal":
                    res = self._do_run_tasks(job, hub, goals=[str(job.params.get("goal") or "").strip()])
                elif job.kind == "run_batch":
                    res = self._do_run_tasks(
                        job,
                        hub,
                        goals=[str(g).strip() for g in (job.params.get("goals") or []) if str(g).strip()],
                        tasks_csv=str(job.params.get("tasks") or "").strip(),
                    )
                elif job.kind == "study_video":
                    res = self._do_study_video(job, hub)
                elif job.kind == "stk_race":
                    res = self._do_stk_race(job, hub)
                elif job.kind == "pack":
                    res = self._do_pack(job, hub)
                else:
                    res = self._do_evolve(job, hub)

                after_rep = _compute_xp(hub.root_dir, hub)
                with self._lock:
                    job.xp_after = int(after_rep["xp"])
                    job.xp_delta = job.xp_after - job.xp_before
                    job.level_after = int(after_rep["level"])
                    job.result = res
                    job.progress = 1.0
                    job.status = "stopped" if self._cancel_ev.is_set() else "done"
                    job.finished_at = _now()
            except Exception as exc:  # noqa: BLE001
                after_rep = _compute_xp(hub.root_dir, hub)
                with self._lock:
                    job.xp_after = int(after_rep["xp"])
                    job.xp_delta = job.xp_after - job.xp_before
                    job.level_after = int(after_rep["level"])
                    job.error = f"{type(exc).__name__}: {exc}"
                    job.status = "stopped" if self._cancel_ev.is_set() else "failed"
                    job.finished_at = _now()
                self._log(job, f"[error] {job.error}")
            finally:
                with self._lock:
                    self._active_proc = None
                    if self._active_job_id == jid:
                        self._active_job_id = ""
                self._persist()

    # ------------------------------------------------------------------ Job Executors

    def _run_subprocess(self, job: XPJob, cmd: list[str]) -> int:
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        with self._lock:
            self._active_proc = proc
        assert proc.stdout is not None
        for ln in proc.stdout:
            self._log(job, ln)
            if self._cancel_ev.is_set():
                proc.terminate()
                break
        rc = proc.wait()
        with self._lock:
            self._active_proc = None
        return int(rc)

    def _do_learn_web(self, job: XPJob, hub: HumanKnowledgeHub) -> dict[str, Any]:
        topic = str(job.params.get("topic") or job.params.get("game") or "").strip()
        game = str(job.params.get("game") or topic).strip()[:60] or "通用"
        if not topic:
            raise ValueError("请指定要联网学习的游戏名或主题")

        self._log(job, f"开始联网检索「{topic}」的攻略、机制与避坑经验...")
        job.progress = 0.2
        if self._web_fetcher is not None:
            raw_text = str(self._web_fetcher(topic) or "")
        else:
            from .assistant import desktop_services as ds

            chunks: list[str] = []
            for q in (topic, f"{game} 新手 避坑 按键 技巧"):
                if self._cancel_ev.is_set():
                    break
                try:
                    chunks.append(ds.search_game_guide(q))
                except Exception as exc:  # noqa: BLE001
                    self._log(job, f"检索「{q}」失败：{type(exc).__name__}")
            raw_text = "\n\n".join(c for c in chunks if c)

        if not raw_text.strip() or ("暂未搜到" in raw_text and len(raw_text) < 120):
            raise ValueError(f"网上未搜到关于「{topic}」的有效攻略内容，请换更具体的关键词")

        job.progress = 0.55
        self._log(job, f"已抓取 {len(raw_text)} 字原始攻略，正在提炼结构化经验...")

        # Optional LLM distillation into crisp (when, todo) rules; deterministic fallback always works!
        distilled_rules: list[tuple[str, str]] = []
        use_llm = bool(job.params.get("use_llm", True))
        if use_llm:
            try:
                from .decision.llm_client import chat, extract_json

                arb = getattr(getattr(self.cfg, "decision", None), "arbiter", None)
                planner = getattr(arb, "planner", None)
                if planner is not None and getattr(planner, "model", ""):
                    prompt = (
                        f"你在帮纯视觉+USB键鼠机器人预习「{game}」的实战经验。\n"
                        f"请从下面搜到的攻略片段中提炼 3~5 条最有价值的实操规律与避坑要点，输出严格 JSON 数组："
                        f'[{{"when":"触发场景","todo":"具体操作或避坑策略"}}]。只输出 JSON，不要解释。\n\n'
                        f"{raw_text[:2800]}"
                    )
                    ans = chat(planner, prompt, max_tokens=500)
                    parsed = extract_json(ans)
                    if isinstance(parsed, list):
                        for item in parsed[:5]:
                            if isinstance(item, dict) and item.get("when") and item.get("todo"):
                                distilled_rules.append((str(item["when"]).strip()[:120], str(item["todo"]).strip()[:240]))
            except Exception as exc:  # noqa: BLE001
                self._log(job, f"大模型提炼跳过（{type(exc).__name__}），改用确定性拆条")

        if not distilled_rules:
            # Deterministic clean extraction of non-URL actionable lines
            clean_lines = []
            for ln in re.split(r"[\r\n]+", raw_text):
                s = re.sub(r"^[\d.、\-\*\s]+", "", ln).strip()
                if len(s) < 10 or s.startswith(("http://", "https://", "【游戏攻略检索", "提示：")):
                    continue
                if s not in clean_lines:
                    clean_lines.append(s)
            for idx, ln in enumerate(clean_lines[:4], 1):
                distilled_rules.append((f"{game} 攻略要点 #{idx}", ln[:220]))

        # Persist into game-guides.json + 3-tier HumanKnowledgeHub!
        guides = read_guides()
        prev = str(guides.get(game) or "").strip()
        summary_block = "\n".join(f"- {w}：{t}" for w, t in distilled_rules)
        combined = f"{prev}\n[联网学习 {_now()}]\n{summary_block}".strip() if prev else summary_block
        if len(combined) > 3000:
            combined = combined[-3000:]
        save_guide(game, combined)
        hub.sync_game_guide(game, combined)

        note_ids: list[str] = []
        for w, t in distilled_rules:
            nr = hub.add_or_update_note(w, t, scope=game, kind="supplement", source="xp_learn_web")
            nid = (nr.get("note") or {}).get("id")
            if nid:
                note_ids.append(str(nid))

        self._log(job, f"已向「{game}」沉淀 {len(distilled_rules)} 条经验并更新玩法说明与冠军档案")
        return {
            "game": game,
            "rules_added": len(distilled_rules),
            "note_ids": note_ids,
            "message": f"联网学习完成：已为「{game}」提炼 {len(distilled_rules)} 条核心经验并写入三层知识库",
        }

    def _do_run_tasks(
        self,
        job: XPJob,
        hub: HumanKnowledgeHub,
        *,
        goals: list[str],
        tasks_csv: str = "",
    ) -> dict[str, Any]:
        rounds = max(1, min(5, int(job.params.get("rounds") or 1)))
        no_reflect = bool(job.params.get("no_reflect", False))
        runner = ROOT / "scripts" / "run_real_20_with_video.py"
        if not goals and not tasks_csv:
            raise ValueError("请提供要执行的任务描述或内置任务编号（如 1,7,15）")

        total_units = rounds * (1 if tasks_csv else len(goals))
        done_units = 0
        rc_list: list[int] = []

        for r in range(1, rounds + 1):
            if self._cancel_ev.is_set():
                break
            self._log(job, f"=== 第 {r}/{rounds} 轮修炼开始 ===")
            if tasks_csv:
                cmd = [sys.executable, str(runner), "--out", str(hub.root_dir), "--tasks", tasks_csv]
                if no_reflect:
                    cmd.append("--no-reflect")
                rc_list.append(self._run_subprocess(job, cmd))
                done_units += 1
                job.progress = min(0.92, done_units / max(1, total_units))
            else:
                for g in goals:
                    if self._cancel_ev.is_set():
                        break
                    self._log(job, f"执行任务：{g}")
                    cmd = [sys.executable, str(runner), "--out", str(hub.root_dir), "--goal", g]
                    if no_reflect:
                        cmd.append("--no-reflect")
                    rc_list.append(self._run_subprocess(job, cmd))
                    done_units += 1
                    job.progress = min(0.92, done_units / max(1, total_units))

            if not self._cancel_ev.is_set():
                self._log(job, f"第 {r} 轮完成，自动执行离线蒸馏与记忆整理...")
                self._do_evolve(job, hub, quiet_no_llm=True)

        return {
            "rounds": rounds,
            "executions": len(rc_list),
            "return_codes": rc_list,
            "message": f"已完成 {len(rc_list)} 次实跑与自进化复盘",
        }

    def _do_study_video(self, job: XPJob, hub: HumanKnowledgeHub) -> dict[str, Any]:
        vpath = str(job.params.get("video_path") or "").strip()
        game = str(job.params.get("game") or "").strip()
        if not vpath:
            raise ValueError("请提供本地录像文件路径（.mp4）")
        cmd = [
            sys.executable,
            str(ROOT / "tools" / "xp.py"),
            "video",
            vpath,
            "--out",
            str(hub.root_dir),
            "--every",
            str(float(job.params.get("every") or 5.0)),
            "--max-frames",
            str(int(job.params.get("max_frames") or 12)),
        ]
        if game:
            cmd += ["--game", game]
        if bool(job.params.get("use_vlm", True)):
            cmd.append("--use-vlm")
        rc = self._run_subprocess(job, cmd)
        if rc != 0:
            raise RuntimeError(f"录像学习退出码 {rc}")
        return {"video_path": vpath, "game": game, "message": f"录像「{Path(vpath).name}」离线视觉学习完成"}

    def _do_stk_race(self, job: XPJob, hub: HumanKnowledgeHub) -> dict[str, Any]:
        from .games.supertuxkart.driver import run_stk_evolution

        track = str(job.params.get("track") or "olivermath").strip() or "olivermath"
        laps = max(1, min(5, int(job.params.get("laps") or 1)))
        rounds = max(1, min(10, int(job.params.get("rounds") or 3)))
        round_s = max(15.0, min(300.0, float(job.params.get("round_s") or 75.0)))
        launch = bool(job.params.get("launch", False))
        return run_stk_evolution(
            track=track,
            laps=laps,
            rounds=rounds,
            round_max_s=round_s,
            launch_fresh=launch,
            knowledge_root=hub.root_dir,
            stop_check=self._cancel_ev.is_set,
            on_log=lambda m: self._log(job, m),
        )

    def _do_evolve(self, job: XPJob, hub: HumanKnowledgeHub, *, quiet_no_llm: bool = False) -> dict[str, Any]:
        from .gui_agent import CodeSkillLibrary, SelfEvolver, SkillLibrary, make_postmortem_reflector

        no_llm = quiet_no_llm or bool(job.params.get("no_llm", False))
        skills = self._skill_lib_fn() if callable(self._skill_lib_fn) else SkillLibrary(hub.root_dir / "skills", seed_defaults=True)
        reflector = None
        if not no_llm:
            arb = getattr(getattr(self.cfg, "decision", None), "arbiter", None)
            reflector = make_postmortem_reflector(getattr(arb, "planner", None))
        ev = SelfEvolver(
            skills=skills,
            code_skills=CodeSkillLibrary(hub.root_dir / "code_skills"),
            episodic=hub.episodic,
            memory=hub.memory,
            reflector=reflector,
            history_dir=hub.root_dir,
            always_reflect=not no_llm,
        )
        removed, mem_msg = hub.memory.consolidate()
        logs_dir = hub.root_dir / "logs"
        res = ev.evolve_from_logs(logs_dir) if logs_dir.exists() else {"tasks_analyzed": 0, "avg_efficiency": 0.0, "total_wasted_steps": 0}
        self._log(job, f"复盘 {res.get('tasks_analyzed', 0)} 个任务 | 压缩冗余 {res.get('total_wasted_steps', 0)} 步 | {mem_msg}")
        return {
            **res,
            "memory_removed": removed,
            "message": f"复盘完成：分析 {res.get('tasks_analyzed', 0)} 个任务，{mem_msg}",
        }

    def _do_pack(self, job: XPJob, hub: HumanKnowledgeHub) -> dict[str, Any]:
        from tools import xp as xp_cli

        out_path = self.latest_pack_path()
        argv = ["pack", "--out", str(out_path), "--out-root", str(hub.root_dir)]
        if bool(job.params.get("hid_only", True)):
            argv.append("--hid-only")
        rc = xp_cli.main(argv)
        if rc != 0 or not out_path.exists():
            raise RuntimeError("打包 J1900 大脑包失败")
        size_kb = round(out_path.stat().st_size / 1024.0, 1)
        self._log(job, f"已生成 {out_path.name} ({size_kb} KB)")
        return {
            "path": str(out_path),
            "filename": out_path.name,
            "size_kb": size_kb,
            "download_url": "/api/xp/pack/download",
            "message": f"J1900 大脑包已打包完成（{size_kb} KB），可直接点击下载部署",
        }
