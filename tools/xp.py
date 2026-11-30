"""CMD 经验修炼与 J1900 大脑迁移打包工具 (`tools/xp.py` / `xp.cmd`).

专为「当前在 Windows PC 上用 CMD 快速刷经验 → 将来一键打包部署到 J1900 + USB 摄像头 + RP2040」设计：

常用命令：
  xp status                              查看当前三层大脑经验值面板 & J1900 便携资产统计
  xp teach "遇到弹窗广告就秒按 Esc 关掉"   一句话教经验 / 设本能 / 改开关（复用 Omni 编译器）
  xp ingest 攻略.md --game 跑跑卡丁车      整份文本/攻略文档一键喂进三层知识库
  xp run "去淘宝搜机械键盘按销量排前5"     在桌面实跑单条任务并自动复盘沉淀经验
  xp run --batch tasks.txt               按行批量刷任务清单并逐条复盘
  xp video demo.mp4 --game 火炬之光       离线抽帧看游戏录像，纯视觉提炼规律写入经验库
  xp evolve [--no-llm]                   离线复盘全部历史日志、精简技能、整理 MEMORY.md
  xp pack --out j1900_brain.tar.gz       打包跨平台大脑经验包（自动过滤敏感字段、标出 HID 便携度）
  xp unpack j1900_brain.tar.gz           在 J1900 或新机器上一键恢复高经验值大脑
"""
from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autogame import paths
from autogame.config import load_config, runtime_overlay_path
from autogame.game_guides import read_guides, save_guide
from autogame.game_runtime import GameExperienceEntry
from autogame.gui_agent import BoundedMemory, CodeSkillLibrary, EpisodicMemory, SelfEvolver, SkillLibrary
from autogame.human_teaching import HumanKnowledgeHub, default_knowledge_root
from autogame.omni_compiler import execute_omni

# Actions that map 1:1 to pure J1900 + USB Camera + RP2040 HID (no Windows OS/UIA dependency)
_HID_PORTABLE_ACTIONS: frozenset[str] = frozenset({
    "click_element",
    "type_text",
    "hotkey",
    "scroll",
    "wait_until",
    "extract",
    "done",
    "ask_human",
})
_WIN_ONLY_ACTIONS: frozenset[str] = frozenset({
    "launch",
    "code_act",
    "call_code_agent",
})


def _load_runtime(out_override: str = "") -> tuple[Any, Path, HumanKnowledgeHub]:
    cfg_path = paths.data("config.yaml")
    cfg = load_config(cfg_path if cfg_path.exists() else None)
    root = Path(out_override).resolve() if out_override else default_knowledge_root(cfg)
    root.mkdir(parents=True, exist_ok=True)
    hub = HumanKnowledgeHub(root, cfg=cfg)
    return cfg, root, hub


def _skill_portability(skills_dir: Path) -> dict[str, Any]:
    """Audit skills for J1900 (pure vision + RP2040 HID) portability vs Windows-local helpers."""
    if not skills_dir.exists():
        return {"total": 0, "active": 0, "hid_portable": 0, "win_hybrid": 0, "items": []}
    lib = SkillLibrary(skills_dir, seed_defaults=False)
    cards = lib.load_all(include_drafts=True)
    active = [c for c in cards if c.status == "active"]
    hid_portable = 0
    win_hybrid = 0
    items: list[dict[str, Any]] = []
    for c in cards:
        step_actions = {str(s.get("action") or "") for s in (c.steps or []) if isinstance(s, dict)}
        uses_win = bool(step_actions & _WIN_ONLY_ACTIONS)
        portable = not uses_win
        if portable:
            hid_portable += 1
        else:
            win_hybrid += 1
        items.append({
            "name": c.name,
            "status": c.status,
            "category": c.category,
            "steps": len(c.steps or []),
            "uses": int(getattr(c, "uses", 0) or 0),
            "j1900_hid_portable": portable,
        })
    return {
        "total": len(cards),
        "active": len(active),
        "hid_portable": hid_portable,
        "win_hybrid": win_hybrid,
        "items": items,
    }


def compute_xp_report(root: Path, hub: HumanKnowledgeHub) -> dict[str, Any]:
    ov = hub.overview(summary_limit=50)
    mem_stats = ov["memory_stats"]
    notes = ov["notes"]
    guides = ov["guides"]
    reflexes = ov["conditioned_reflexes"]
    champions = ov["champions"]
    summaries = ov["recent_summaries"]
    ep_items = hub.episodic._load()
    ep_lessons = hub.episodic._load_lessons()
    skills_audit = _skill_portability(root / "skills")
    game_md_files = sorted({p.name for pattern in ("game_memory/*.md", "games/*/*/*/experience/*.md")
                            for p in root.glob(pattern)})

    # Composite XP score (transparent weighted indicator of accumulated usable knowledge)
    xp = (
        len(notes) * 15
        + len(guides) * 20
        + len(reflexes) * 25
        + len(champions) * 30
        + int(mem_stats.get("entries", 0)) * 8
        + len(ep_lessons) * 5
        + skills_audit["active"] * 20
        + len(summaries) * 10
    )
    level = max(1, 1 + xp // 120)
    return {
        "knowledge_root": str(root),
        "xp": xp,
        "level": level,
        "memory": mem_stats,
        "human_notes": len(notes),
        "game_guides": len(guides),
        "conditioned_reflexes": len(reflexes),
        "innate_reflexes": ov["instinct_stats"].get("innate_rules", 0),
        "episodic_runs": len(ep_items),
        "episodic_lessons": len(ep_lessons),
        "task_summaries": len(summaries),
        "champions": len(champions),
        "game_memory_files": game_md_files,
        "skills": {k: v for k, v in skills_audit.items() if k != "items"},
    }


# ------------------------------------------------------------------ Subcommands


def cmd_status(args: argparse.Namespace) -> int:
    _, root, hub = _load_runtime(args.out)
    rep = compute_xp_report(root, hub)
    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return 0
    print("=" * 64)
    print(f"  autogame 大脑经验值面板   Lv.{rep['level']}  (XP: {rep['xp']})")
    print(f"  知识库目录: {rep['knowledge_root']}")
    print("=" * 64)
    print(f"  [脊髓 Tier-0 <2ms] 先天守护 {rep['innate_reflexes']} 条 | 已固化条件反射 {rep['conditioned_reflexes']} 条")
    print(
        f"  [小脑 Tier-1 快环] 技能 {rep['skills']['active']}/{rep['skills']['total']} 激活 "
        f"(纯 HID 便携 {rep['skills']['hid_portable']} / Win 混合 {rep['skills']['win_hybrid']})"
    )
    print(
        f"  [大脑 Tier-2 经验] 人工经验 {rep['human_notes']} 条 | 玩法说明 {rep['game_guides']} 份 "
        f"| 长期记忆 {rep['memory']['entries']} 条 ({rep['memory']['used_chars']}/{rep['memory']['budget_chars']} 字符)"
    )
    print(
        f"  [自进化沉淀资产]   情景教训 {rep['episodic_lessons']} 条 | 任务总结 {rep['task_summaries']} 份 "
        f"| 冠军策略 {rep['champions']} 个 | 游戏经验库 {len(rep['game_memory_files'])} 份"
    )
    if rep["game_memory_files"]:
        print(f"  游戏档案: {', '.join(rep['game_memory_files'][:8])}")
    print("-" * 64)
    print("  提示: 跑完经验后执行 `xp pack --out j1900_brain.tar.gz` 即可一键打包带到 J1900。")
    return 0


def cmd_teach(args: argparse.Namespace) -> int:
    cfg, _, hub = _load_runtime(args.out)
    text = " ".join(args.text).strip()
    cfg_path = str(paths.data("config.yaml")) if paths.data("config.yaml").exists() else ""
    res = execute_omni(
        text,
        cfg=cfg,
        config_path=cfg_path,
        human_hub=hub,
        skill_lib_fn=lambda: SkillLibrary(hub.root_dir / "skills", seed_defaults=False),
        mode=args.mode,
        scope=args.scope,
    )
    print(f"[{res.get('intent', 'ok')}] {res.get('message', '')}")
    if res.get("detail"):
        print(f"  -> {res['detail']}")
    return 0 if res.get("ok") else 1


def cmd_ingest(args: argparse.Namespace) -> int:
    cfg, _, hub = _load_runtime(args.out)
    src = Path(args.file)
    if not src.exists():
        print(f"[error] 文件不存在: {src}", file=sys.stderr)
        return 2
    content = src.read_text(encoding="utf-8", errors="ignore").strip()
    if not content:
        print(f"[error] 文件为空: {src}", file=sys.stderr)
        return 2
    scope = (args.game or src.stem).strip()
    res = execute_omni(
        content,
        cfg=cfg,
        human_hub=hub,
        mode="ingest",
        scope=scope,
    )
    print(f"[ingest] {res.get('message', '')}")
    if res.get("detail"):
        print(f"  -> {res['detail']}")
    return 0


def cmd_evolve(args: argparse.Namespace) -> int:
    cfg, root, hub = _load_runtime(args.out)
    skills = SkillLibrary(root / "skills", seed_defaults=True)
    code_skills = CodeSkillLibrary(root / "code_skills")
    reflector = None
    if not args.no_llm:
        from autogame.gui_agent import make_postmortem_reflector

        arb = getattr(getattr(cfg, "decision", None), "arbiter", None)
        reflector = make_postmortem_reflector(getattr(arb, "planner", None))
    ev = SelfEvolver(
        skills=skills,
        code_skills=code_skills,
        episodic=hub.episodic,
        memory=hub.memory,
        reflector=reflector,
        history_dir=root,
        always_reflect=not args.no_llm,
    )
    removed, mem_msg = hub.memory.consolidate()
    logs_dir = root / "logs"
    if logs_dir.exists():
        summary = ev.evolve_from_logs(logs_dir)
    else:
        summary = {"tasks_analyzed": 0, "avg_efficiency": 0.0, "total_wasted_steps": 0, "results": []}
    print(
        f"[evolve] 复盘任务={summary['tasks_analyzed']} | 平均有效率={int(summary['avg_efficiency'] * 100)}% "
        f"| 压缩冗余步={summary['total_wasted_steps']} | {mem_msg} (合并 {removed} 条)"
    )
    rep = compute_xp_report(root, hub)
    print(f"[xp] 当前大脑等级 Lv.{rep['level']} (XP: {rep['xp']})")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    runner = ROOT / "scripts" / "run_real_20_with_video.py"
    py = sys.executable
    base_cmd = [py, str(runner), "--out", args.out or "logs/real_videos"]
    if args.no_reflect:
        base_cmd.append("--no-reflect")

    if args.batch:
        bf = Path(args.batch)
        if not bf.exists():
            print(f"[error] 批量任务文件不存在: {bf}", file=sys.stderr)
            return 2
        goals = [ln.strip() for ln in bf.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]
        print(f"[batch] 共加载 {len(goals)} 条修炼任务，开始顺序执行并自动沉淀经验...")
        rc = 0
        for i, g in enumerate(goals, 1):
            print(f"\n>>> [{i}/{len(goals)}] {g}", flush=True)
            r = subprocess.run(base_cmd + ["--goal", g], check=False)
            if r.returncode != 0:
                rc = r.returncode
        return rc

    if args.tasks:
        return subprocess.run(base_cmd + ["--tasks", args.tasks], check=False).returncode

    goal = " ".join(args.goal or []).strip()
    if not goal:
        print("用法: xp run \"任务目标\" 或 xp run --tasks 1,7,15 或 xp run --batch tasks.txt", file=sys.stderr)
        return 2
    return subprocess.run(base_cmd + ["--goal", goal], check=False).returncode


def cmd_video(args: argparse.Namespace) -> int:
    """Offline pure-vision video study: extract distinct keyframes from MP4 and distill into 3-tier memory."""
    import cv2
    import numpy as np

    cfg, root, hub = _load_runtime(args.out)
    vpath = Path(args.video)
    if not vpath.exists():
        print(f"[error] 视频文件不存在: {vpath}", file=sys.stderr)
        return 2

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        print(f"[error] 无法打开视频: {vpath}", file=sys.stderr)
        return 2

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step_frames = max(1, int(round(fps * max(0.5, float(args.every)))))
    max_frames = max(1, int(args.max_frames))

    sampled: list[tuple[float, np.ndarray, float]] = []
    prev_small: np.ndarray | None = None
    idx = 0
    try:
        while len(sampled) < max_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90))
            delta = float(np.mean(np.abs(small.astype(np.float32) - prev_small.astype(np.float32)))) if prev_small is not None else 99.0
            if delta >= float(args.min_delta):
                sampled.append((round(idx / max(1.0, fps), 1), frame, round(delta, 1)))
                prev_small = small
            idx += step_frames
            if total_frames > 0 and idx >= total_frames:
                break
    finally:
        cap.release()

    game = (args.game or vpath.stem).strip()
    if not sampled:
        print("[video] 未采样到有效变化帧。")
        return 1

    # Save sampled keyframes for visual audit & template extraction
    out_frames = root / "video_study" / f"{game}_{vpath.stem}"
    out_frames.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []
    scene_notes: list[str] = []

    from autogame.game_tools import analyze_game_hud

    for i, (ts_s, frame, delta) in enumerate(sampled, 1):
        fp = out_frames / f"kf_{i:02d}_{int(ts_s)}s.jpg"
        cv2.imwrite(str(fp), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        saved_paths.append(str(fp))
        hud = analyze_game_hud(frame)
        hp = hud.get("hp_ratio")
        mp = hud.get("mp_ratio")
        hp_str = f"HP={hp:.0%}" if isinstance(hp, (int, float)) else "HP=?"
        mp_str = f"MP={mp:.0%}" if isinstance(mp, (int, float)) else ""
        scene_notes.append(f"t={ts_s}s(Δ={delta}, {hp_str}{' ' + mp_str if mp_str else ''})")

    # Optional VLM analysis on up to 4 representative frames if --use-vlm and planner configured
    vlm_insights: list[str] = []
    if args.use_vlm:
        from autogame.decision.llm_client import chat
        from autogame.gui_agent.prompt import encode_screenshot_b64

        arb = getattr(getattr(cfg, "decision", None), "arbiter", None)
        ep = getattr(arb, "planner", None)
        if ep is not None and getattr(ep, "model", ""):
            pick_indices = sorted({0, len(sampled) // 3, (2 * len(sampled)) // 3, len(sampled) - 1})
            for pi in pick_indices[:4]:
                ts_s, fr, _ = sampled[pi]
                b64 = encode_screenshot_b64(fr)
                prompt = (
                    f"你在帮纯视觉+USB键鼠机器人学习游戏「{game}」。"
                    f"这是录像第 {ts_s}s 的画面，请用 1-2 句极简中文总结："
                    "当前界面是什么、核心视觉锚点（血条/按钮/弹窗/危险提示）在哪、推荐的键盘或鼠标应对策略。"
                )
                try:
                    ans = chat(ep, prompt, image_b64=b64, max_tokens=160)
                    if ans and ans.strip():
                        vlm_insights.append(f"[{ts_s}s] {ans.strip()[:160]}")
                except Exception as exc:  # noqa: BLE001
                    print(f"  [warn] VLM 分析 {ts_s}s 跳过: {type(exc).__name__}")

    lesson_summary = (
        "；".join(vlm_insights)
        if vlm_insights
        else f"从录像 {vpath.name} 提取 {len(sampled)} 个关键视觉场景（{', '.join(scene_notes[:5])}），已归档至 {out_frames.name}"
    )
    hub.experience_store.record(GameExperienceEntry(
        game=game,
        scene="video_study",
        situation=f"离线录像学习 {vpath.name} ({len(sampled)} 关键帧)",
        action_taken="纯视觉场景与HUD锚点采样",
        outcome="win",
        reward=0.8,
        lesson=lesson_summary[:280],
        tags=["video_study", "j1900_vision"],
    ))
    hub.experience_store.consolidate_markdown(game)
    hub.memory.add(f"[录像学习][{game}] {lesson_summary[:140]}", auto_consolidate=True)
    if vlm_insights:
        for ins in vlm_insights:
            hub.add_or_update_note(f"录像场景 {ins[:32]}", ins, scope=game, kind="supplement", source="video_study")

    print(
        f"[video] 完成「{game}」离线学习：采样 {len(sampled)} 帧（saved -> {out_frames}）"
        + (f"，VLM 提炼 {len(vlm_insights)} 条规律" if vlm_insights else "（纯 CPU 视觉采样，加 --use-vlm 可用视觉大模型提炼打法）")
    )
    return 0


def _sanitize_runtime_yaml(path: Path) -> bytes:
    """Strip any secrets (token/password/api_key) before packing config.runtime.yaml."""
    import yaml

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        return b""

    def _scrub(d: Any) -> Any:
        if isinstance(d, dict):
            return {
                k: _scrub(v)
                for k, v in d.items()
                if not any(s in str(k).lower() for s in ("token", "password", "secret", "api_key"))
            }
        return d

    cleaned = _scrub(raw)
    return yaml.safe_dump(cleaned, allow_unicode=True, sort_keys=False).encode("utf-8")


def cmd_pack(args: argparse.Namespace) -> int:
    """Package all cross-platform 3-tier experience assets into a portable J1900 brain archive."""
    _, root, hub = _load_runtime(args.out_root)
    out_file = Path(args.out).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)

    rep = compute_xp_report(root, hub)
    skills_audit = _skill_portability(root / "skills")

    # Files inside knowledge root to pack
    single_files = (
        "human_notes.json",
        "HUMAN_TEACHING.md",
        "MEMORY.md",
        "episodic.json",
        "episodic_lessons.json",
        "conditioned_reflexes.json",
        "evolution_history.jsonl",
        "task_summaries.md",
    )
    sub_dirs = ("skills", "game_memory", "strategy_evolution", "games")

    included: list[str] = []
    skipped_win_only: list[str] = []
    portable_skill_names = {it["name"] for it in skills_audit["items"] if it["j1900_hid_portable"]}

    with tarfile.open(out_file, "w:gz") as tar:
        for fn in single_files:
            fp = root / fn
            if fp.exists() and fp.is_file():
                arc = f"knowledge/{fn}"
                tar.add(fp, arcname=arc)
                included.append(arc)

        for sd in sub_dirs:
            dpath = root / sd
            if not dpath.exists():
                continue
            for fp in sorted(dpath.rglob("*")):
                if not fp.is_file():
                    continue
                relative = fp.relative_to(dpath)
                if sd == "games" and ("debug" in relative.parts or fp.suffix == ".lock"):
                    continue
                if sd == "skills" and args.hid_only and fp.stem not in portable_skill_names:
                    skipped_win_only.append(fp.name)
                    continue
                arc = f"knowledge/{sd}/{relative.as_posix()}"
                tar.add(fp, arcname=arc)
                included.append(arc)

        # Data-root game-guides.json
        guides_path = paths.data("game-guides.json")
        if guides_path.exists():
            tar.add(guides_path, arcname="data/game-guides.json")
            included.append("data/game-guides.json")

        # Sanitized config.runtime.yaml (secrets scrubbed!)
        overlay = runtime_overlay_path(paths.data("config.yaml"))
        if overlay.exists():
            clean_bytes = _sanitize_runtime_yaml(overlay)
            ti = tarfile.TarInfo("data/config.runtime.yaml")
            ti.size = len(clean_bytes)
            ti.mtime = int(time.time())
            tar.addfile(ti, io.BytesIO(clean_bytes))
            included.append("data/config.runtime.yaml")

        # Write portable manifest.json
        manifest = {
            "format_version": 1,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "target_architecture": "J1900 + USB Camera + RP2040 USB HID",
            "hid_only": bool(args.hid_only),
            "xp_summary": rep,
            "skills_portability": skills_audit,
            "included_files": included,
            "skipped_windows_only_skills": skipped_win_only,
        }
        m_bytes = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
        ti = tarfile.TarInfo("manifest.json")
        ti.size = len(m_bytes)
        ti.mtime = int(time.time())
        tar.addfile(ti, io.BytesIO(m_bytes))

    size_kb = round(out_file.stat().st_size / 1024.0, 1)
    print(f"[pack] J1900 经验大脑包已生成: {out_file} ({size_kb} KB)")
    print(
        f"  -> 等级 Lv.{rep['level']} (XP {rep['xp']}) | 打包文件 {len(included)} 个"
        + (f" | 过滤 Windows 专用技能 {len(skipped_win_only)} 个" if skipped_win_only else "")
    )
    print("  -> 在 J1900 上部署后执行: python tools/xp.py unpack " + out_file.name)
    return 0


def cmd_unpack(args: argparse.Namespace) -> int:
    """Restore a packed J1900 brain archive into target data root safely (no path traversal)."""
    archive = Path(args.archive).resolve()
    if not archive.exists():
        print(f"[error] 找不到大脑包: {archive}", file=sys.stderr)
        return 2

    target_data = Path(args.target).resolve() if args.target else paths.data_root()
    target_knowledge = target_data / "logs" / "real_videos"
    target_knowledge.mkdir(parents=True, exist_ok=True)

    restored = 0
    manifest: dict[str, Any] = {}
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            name = member.name.lstrip("/")
            if ".." in Path(name).parts:
                continue
            fh = tar.extractfile(member)
            if fh is None:
                continue
            payload = fh.read()
            if name == "manifest.json":
                try:
                    manifest = json.loads(payload.decode("utf-8"))
                except Exception:  # noqa: BLE001
                    pass
                continue
            if name.startswith("knowledge/"):
                rel = name[len("knowledge/") :]
                dst = target_knowledge / rel
            elif name.startswith("data/"):
                rel = name[len("data/") :]
                dst = target_data / rel
            else:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            # Merge game-guides.json cleanly instead of clobbering existing guides
            if dst.name == "game-guides.json" and dst.exists() and not args.overwrite:
                try:
                    old_g = json.loads(dst.read_text(encoding="utf-8"))
                    new_g = json.loads(payload.decode("utf-8"))
                    if isinstance(old_g, dict) and isinstance(new_g, dict):
                        old_g.update(new_g)
                        dst.write_text(json.dumps(old_g, ensure_ascii=False, indent=2), encoding="utf-8")
                        restored += 1
                        continue
                except Exception:  # noqa: BLE001
                    pass
            dst.write_bytes(payload)
            restored += 1

    xp_info = manifest.get("xp_summary") or {}
    print(
        f"[unpack] 已恢复 {restored} 个大脑经验文件到 {target_data}"
        + (f"（原包等级 Lv.{xp_info.get('level')} / XP {xp_info.get('xp')}）" if xp_info else "")
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="xp", description="autogame CMD 经验修炼与 J1900 大脑迁移打包工具")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("status", help="查看当前三层大脑经验值面板")
    p_st.add_argument("--out", default="", help="自定义知识库目录（默认 logs/real_videos）")
    p_st.add_argument("--json", action="store_true", help="以 JSON 格式输出")
    p_st.set_defaults(fn=cmd_status)

    p_te = sub.add_parser("teach", help="一句话教经验 / 设本能 / 改配置（复用 Omni 编译器）")
    p_te.add_argument("text", nargs="+", help="自然语言句子")
    p_te.add_argument("--mode", default="auto", choices=["auto", "teach", "reflex", "config", "ingest", "review"])
    p_te.add_argument("--scope", default="", help="显式指定适用游戏/应用范围")
    p_te.add_argument("--out", default="", help="自定义知识库目录")
    p_te.set_defaults(fn=cmd_teach)

    p_in = sub.add_parser("ingest", help="整份攻略/笔记文件一键吃进三层知识库")
    p_in.add_argument("file", help="本地 .txt / .md 文件路径")
    p_in.add_argument("--game", default="", help="游戏/应用名（默认取文件名）")
    p_in.add_argument("--out", default="", help="自定义知识库目录")
    p_in.set_defaults(fn=cmd_ingest)

    p_run = sub.add_parser("run", help="快速跑单条或批量真实任务并自动沉淀经验")
    p_run.add_argument("goal", nargs="*", help="单条任务描述")
    p_run.add_argument("--tasks", default="", help="跑内置 20 任务中的指定编号，如 1,7,15")
    p_run.add_argument("--batch", default="", help="每行一条任务的 .txt 文件路径")
    p_run.add_argument("--no-reflect", action="store_true", help="仅做 0ms 确定性蒸馏，不调云端")
    p_run.add_argument("--out", default="logs/real_videos", help="输出与知识库目录")
    p_run.set_defaults(fn=cmd_run)

    p_vid = sub.add_parser("video", help="离线看游戏录像（MP4），纯视觉抽帧提炼经验（J1900 同构视角）")
    p_vid.add_argument("video", help="游戏实录或攻略视频路径（.mp4/.mkv/.avi）")
    p_vid.add_argument("--game", default="", help="游戏名称")
    p_vid.add_argument("--every", type=float, default=5.0, help="每隔多少秒抽一帧（默认 5.0）")
    p_vid.add_argument("--max-frames", type=int, default=12, help="最多保留多少个变化关键帧（默认 12）")
    p_vid.add_argument("--min-delta", type=float, default=4.0, help="跳过静止帧的最小灰度帧差")
    p_vid.add_argument("--use-vlm", action="store_true", help="调用已配置的视觉大模型深度提炼打法")
    p_vid.add_argument("--out", default="", help="自定义知识库目录")
    p_vid.set_defaults(fn=cmd_video)

    p_ev = sub.add_parser("evolve", help="离线复盘全部历史运行日志并整理三层记忆库")
    p_ev.add_argument("--no-llm", action="store_true", help="仅用 0ms 确定性蒸馏，不调云端")
    p_ev.add_argument("--out", default="", help="自定义知识库目录")
    p_ev.set_defaults(fn=cmd_evolve)

    p_pk = sub.add_parser("pack", help="一键打包可迁移到 J1900 + USB 摄像头 + RP2040 的高经验大脑包")
    p_pk.add_argument("--out", default="j1900_brain_pack.tar.gz", help="输出 .tar.gz 路径")
    p_pk.add_argument("--out-root", default="", help="源知识库目录（默认 logs/real_videos）")
    p_pk.add_argument("--hid-only", action="store_true", help="仅打包纯视觉+HID便携技能，过滤 Windows 专用脚本技能")
    p_pk.set_defaults(fn=cmd_pack)

    p_un = sub.add_parser("unpack", help="在 J1900 或新机器上一键恢复大脑经验包")
    p_un.add_argument("archive", help="大脑包 .tar.gz 路径")
    p_un.add_argument("--target", default="", help="目标数据根目录（默认当前 AUTOGAME_DATA / 仓库根）")
    p_un.add_argument("--overwrite", action="store_true", help="覆盖而非合并 game-guides.json")
    p_un.set_defaults(fn=cmd_unpack)

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
