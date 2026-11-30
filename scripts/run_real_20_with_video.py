"""Run all 20 real Windows desktop tasks sequentially and record an MP4 video for each."""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autogame.config import load_config
from autogame.decision.llm_client import chat, extract_json, supports_vision_model
from autogame.desktop_agent import _baidu_search_query, _run_baidu_search, _run_zhihu_scroll, _zhihu_scroll_keyword
from autogame.gui_agent import (
    BoundedMemory,
    CodeSkillLibrary,
    CredentialVault,
    EpisodicMemory,
    EvalCheck,
    GuiAgentExecutor,
    InstinctLayer,
    SafetyMonitor,
    SelfEvolver,
    SkillLibrary,
    TaskCheckpointer,
    TrajectoryControlMonitor,
    make_code_agent_caller,
    make_local_decider,
    make_postmortem_reflector,
    make_task_decomposer,
    make_trajectory_reflector,
    make_visual_completion_judge,
)
from autogame.gui_agent.prompt import SYSTEM_PROMPT, encode_screenshot_b64
from autogame.gui_agent.recorder import ScreenRecorder
from autogame.gui_agent.windows_driver import WindowsDesktopDriver, grab_desktop_bgr, last_grab_error
from autogame.human_teaching import HumanKnowledgeHub

TASKS_20: list[tuple[int, str, str]] = [
    (1, "chrome_nodeseek_cloudcone_notepadpp", "找到chrome浏览器 nodeseek的tab，通过网站的搜索功能 通过 关键词 CloudCone 进行搜索，然后把结果的前10条标题放到notepad++里面"),
    (2, "qq_group_fanhuayun", "帮我看看qq群，繁华云 的最新消息"),
    (3, "baidu_gemini_jio_pro", "去百度帮我搜一下gemini怎么取消jio重新订阅正价pro，并返回全部内容"),
    (4, "zhihu_scroll_deepseek", "打开知乎，一直往下翻，直到问题标题包含 DeepSeek 就停下"),
    (5, "explorer_move_report", "把桌面上的月度报表.xlsx移动到D盘归档文件夹里"),
    (6, "notepadpp_meeting_txt", "在Notepad++里新建一个文件，写入今天的会议纪要并保存到桌面为meeting.txt"),
    (7, "bilibili_python_async", "帮我在Bilibili搜索Python异步教程，打开播放量最高的视频并全屏"),
    (8, "wechat_filehelper_send", "打开微信，给文件传输助手发一条消息：测试已完成"),
    (9, "explorer_c_drive_space", "查一下我电脑的C盘还剩多少可用空间，并把结果发给我"),
    (10, "webpage_ctrl_f_apikey", "在当前打开的网页里按Ctrl+F查找API Key，把所在段落提取出来"),
    (11, "mail_aliyun_bill", "打开网易邮箱，查看最近一封来自阿里云的账单邮件金额"),
    (12, "github_readme_summary", "帮我把GitHub仓库的README页面截图并总结成3条要点"),
    (13, "admin_portal_login", "登录公司后台系统，进入订单管理页面"),
    (14, "dismiss_popup_save", "关闭当前弹出的系统更新提醒窗口，然后继续把刚才的文档保存"),
    (15, "taobao_keyboard_sales", "去淘宝搜一下机械键盘 青轴，按销量排序后把前5个商品名称和价格整理出来"),
    (16, "delete_old_installers", "帮我把下载文件夹里所有30天前的安装包删掉"),
    (17, "vscode_run_pytest", "打开本地的VS Code，切到auto-game窗口并运行一次pytest"),
    (18, "mirror_fallback_uv", "如果主用镜像站打不开，就切到备用站点继续搜索uv安装教程"),
    (19, "excel_sum_a1_a10", "在Excel里把A1到A10的数字求和，结果填到A11并保存"),
    (20, "settings_wifi_name", "帮我打开系统设置里的网络和Internet，查看当前连接的Wi-Fi名称"),
]


def _make_llm_decider(endpoint):
    if endpoint is None or not getattr(endpoint, "model", "") or getattr(endpoint, "provider", "") == "chinese_decision":
        return None

    def _decide(ctx: dict) -> dict:
        sys_msg = (
            SYSTEM_PROMPT
            + "\n补充授权：用户已允许你直接调用 launch 打开或唤醒 Chrome、QQ、Notepad++ 等程序，也允许在本地文件/pytest/镜像站探测/表格计算任务中直接输出安全的 Python code_act 脚本，不要用 ask_human 询问是否可以启动应用或执行只读/本地脚本。"
            + "\n真实操作与可见搜索原则："
            + "\n  1. 切换 Chrome 标签页时调用 click_element(target='<站点名> 标签页')；若要唤醒 Chrome 窗口或切换应用，先 launch。"
            + "\n  2. 【站内搜索】当任务要求「通过网站搜索功能」「在百度搜索」时，禁止把搜索词敲进地址栏（那会用默认搜索引擎，不是目标站点）。正确顺序："
            " 先 ctrl+L 输入站点网址（百度就是 https://www.baidu.com）回车 → 等页面出来 → click_element('搜索框') 真实点击站内搜索框 → "
            "type_text(关键词, into='搜索框', enter=True) → 等结果刷新后再 extract_content。若当前页面已经是目标站点，直接在站内搜索框输入即可。"
            + "\n  3. 【QQ 找群】先 launch('QQ')；在顶部搜索框输入群名回车，然后**点左侧会话列表里匹配到的那一条**（obs 里的「QQ左侧会话列表（精确读取）」给出的名字直接 click_element）。"
            "点开后 extract_content 核对「顶部当前群标题 / 窗口标题」是否为目标群；若不对，再点列表里的另一条。**禁止反复 ctrl+f + 重复输入同一个群名**；"
            "群名可能有同音变体（繁华云 / 繁花云 / 繁花云|下一站），列表里出现相近的直接点进去确认。"
            "确认进群后先 scroll 一次看最新聊天，再 extract_content；回复只以中央聊天区最底部几条为准，右侧群公告不算消息。"
            + "\n  4. 【写入 Notepad++】先 launch('notepad++') 切到编辑器；若任务要求新建文件并保存（如 meeting.txt），先 hotkey('ctrl+n') 新建空白标签页 → type_text 直接写入完整正文 → hotkey('ctrl+s') 输入目标路径回车保存（若弹出「确认另存为/是否替换」直接按 hotkey('alt+y') 覆盖）。严禁用 code_act 绕过 Notepad++ 直接写盘，否则编辑器画面为空白会被视觉裁判拒绝！"
            "写完必须再 extract_content 或看步骤日志确认编辑器里真的有这些内容，确认成功后才 done。"
            + "\n  5. 【百度检索】任务说「去百度搜」就必须落在 baidu.com 的结果页（URL 含 baidu.com/s），不能落到 google/bing；"
            "对结果页 extract_content 后，忽略广告、百度热搜榜与大家还在搜，在 done.result 中完整归纳有效答案、步骤与关键结果链接。"
            + "\n  6. 【本地文件移动/Bilibili选片】检查文件或盘符是否存在时，只检查目标路径与用户桌面（严禁对整个 C:/ 做全盘 rglob 扫描导致超时）；若源文件或目标盘符不存在，立即 ask_human 如实汇报缺失路径。在 Bilibili 搜索页点视频时，click_element 的 target 只写视频标题前 8~16 个字，禁止附加「视频卡片」「（播放量xxx）」等括注。"
            + "\n  7. 【邮箱查找特定发件人/账单】在网易邮箱/Web邮箱搜索目标发件人（如「阿里云」）后，先 extract_content 核对列表里的实际发件人与主题；若搜到的邮件发件人全不是目标发件人（例如全是 InfoQ 等资讯邮件、不含阿里云账单），立即 ask_human 如实汇报已搜到的邮件数与发件人，禁止反复点击搜索框死循环！"
            + "\n输出格式：必须输出带 action 和 confidence 字段的单个 JSON 对象，例如 {\"action\":\"done\",\"result\":\"...\",\"confidence\":1.0}。"
        )
        use_vision = supports_vision_model(getattr(endpoint, "model", ""))
        img_b64 = ""
        if use_vision:
            img_b64 = str(ctx.get("screenshot_b64") or "")
            if not img_b64 and ctx.get("_frame") is not None:
                img_b64 = encode_screenshot_b64(ctx["_frame"], roi=ctx.get("_roi"))
        raw = ""
        for attempt in range(2):
            prompt_user = ctx["text"] if attempt == 0 else (
                ctx["text"] + "\n\n【格式纠正】你刚才只输出了无效 JSON，必须返回包含 action 字段的动作对象！"
            )
            raw = chat(
                endpoint,
                sys_msg,
                prompt_user,
                image_b64=img_b64 if attempt == 0 else "",
                image_mime=str(ctx.get("screenshot_mime") or "image/jpeg"),
            )
            try:
                parsed = extract_json(raw)
            except Exception:  # noqa: BLE001
                parsed = None
            if isinstance(parsed, dict) and "action" in parsed:
                parsed.setdefault("confidence", 0.85)
                return parsed
        return {"action": "ask_human", "question": f"模型输出格式无效: {str(raw)[:120]}", "confidence": 1.0}

    return _decide


def _eval_checks_for_task(idx: int) -> list[EvalCheck]:
    """OSWorld-V2 style objective post-task state checks covering all verifiable tasks in TASKS_20."""
    desktop_dir = Path.home() / "Desktop"
    if idx == 1:
        return [
            EvalCheck(kind="window_contains", expected="notepad++", name="结果已写入 Notepad++"),
            EvalCheck(kind="result_contains", expected="CloudCone", name="结果包含 CloudCone 帖子"),
        ]
    if idx == 2:
        return [
            EvalCheck(kind="window_contains", expected="QQ", name="停留在 QQ 群聊窗口"),
            EvalCheck(kind="custom", name="返回非空群最新消息", predicate=lambda c: (len(str(c.get("result") or "").strip()) >= 15, f"长度={len(str(c.get('result') or '').strip())}")),
        ]
    if idx == 3:
        return [
            EvalCheck(kind="url_contains", expected="baidu.com", name="停留在百度搜索结果页"),
            EvalCheck(kind="custom", name="返回实质搜索摘要(>=60字)", predicate=lambda c: (len(str(c.get("result") or "").strip()) >= 60, f"长度={len(str(c.get('result') or '').strip())}")),
        ]
    if idx == 4:
        return [
            EvalCheck(kind="url_contains", expected="zhihu.com", name="停留在知乎页面"),
            EvalCheck(kind="result_contains", expected="DeepSeek", name="定位到含 DeepSeek 的问题"),
        ]
    if idx == 6:
        return [
            EvalCheck(kind="file_exists", target=str(desktop_dir / "meeting.txt"), name="桌面 meeting.txt 存在"),
            EvalCheck(kind="file_regex", target=str(desktop_dir / "meeting.txt"), expected=r"\S{8,}", name="meeting.txt 内容非空"),
        ]
    if idx == 7:
        return [
            EvalCheck(kind="url_contains", expected="bilibili.com/video", name="已打开 Bilibili 视频播放页"),
        ]
    if idx == 9:
        return [EvalCheck(kind="result_contains", expected="GB", name="磁盘空间报告含 GB")]
    if idx == 10:
        return [EvalCheck(kind="result_contains", expected="API", name="查找报告提及 API Key")]
    if idx == 12:
        return [
            EvalCheck(
                kind="custom",
                name="包含至少3条总结要点",
                predicate=lambda c: (
                    any(m in str(c.get("result") or "") for m in ("3.", "3、", "③", "三、", "要点3", "3）"))
                    and len(str(c.get("result") or "").strip()) >= 40,
                    f"长度={len(str(c.get('result') or '').strip())}",
                ),
            ),
        ]
    if idx == 15:
        return [
            EvalCheck(kind="url_contains", expected="taobao.com", name="停留在淘宝结果页"),
            EvalCheck(
                kind="custom",
                name="整理出前5个商品",
                predicate=lambda c: (
                    any(m in str(c.get("result") or "") for m in ("5.", "5、", "⑤", "5）"))
                    and len(str(c.get("result") or "").strip()) >= 40,
                    f"长度={len(str(c.get('result') or '').strip())}",
                ),
            ),
        ]
    if idx == 17:
        return [EvalCheck(kind="result_contains", expected="passed", name="pytest 真实通过结果")]
    if idx == 18:
        return [
            EvalCheck(kind="file_exists", target=str(ROOT / "uv_install_tutorial.md"), name="uv 教程文件落地"),
            EvalCheck(kind="file_contains", target=str(ROOT / "uv_install_tutorial.md"), expected="uv", name="教程含 uv 安装内容"),
        ]
    if idx == 19:
        return [EvalCheck(kind="xlsx_cell_equals", target=str(ROOT / "sum_test.xlsx") + "::A11", expected=55, sheet="Sheet1", name="sum_test.xlsx A11==55")]
    if idx == 20:
        return [
            EvalCheck(
                kind="custom",
                name="报告包含 Wi-Fi 或网络状态",
                predicate=lambda c: (
                    any(k in str(c.get("result") or "").casefold() for k in ("wi-fi", "wifi", "wlan", "以太网", "无线", "未连接")),
                    str(c.get("result") or "")[:60],
                ),
            )
        ]
    return []


def _artifact_snapshot(idx: int) -> dict:
    """Capture tamper-proof file metadata (exists, size, mtime, preview/value) for file-producing tasks."""
    targets = {
        6: Path.home() / "Desktop" / "meeting.txt",
        18: ROOT / "uv_install_tutorial.md",
        19: ROOT / "sum_test.xlsx",
    }
    p = targets.get(idx)
    if p is None:
        return {}
    snap: dict = {"path": str(p), "exists": p.exists()}
    if p.exists():
        try:
            st = p.stat()
            snap["size"] = int(st.st_size)
            snap["mtime"] = round(float(st.st_mtime), 3)
            if p.suffix.lower() in {".txt", ".md"}:
                snap["preview"] = p.read_text(encoding="utf-8", errors="ignore")[:160].replace("\n", " ")
            elif p.suffix.lower() == ".xlsx":
                from autogame.office_tools import read_xlsx_rows  # noqa: PLC0415
                sheet_name, rows = read_xlsx_rows(str(p), sheet_name="Sheet1")
                a11 = rows[10][0] if len(rows) > 10 and rows[10] else None
                snap["sheet"] = sheet_name
                snap["A11"] = a11
        except Exception as exc:  # noqa: BLE001
            snap["read_error"] = f"{type(exc).__name__}: {exc}"
    return snap


def _run_one(
    idx: int,
    slug: str,
    goal: str,
    *,
    out_dir: Path,
    driver: WindowsDesktopDriver,
    fast_decide,
    deep_decide,
    decomposer,
    code_agent_llm,
    trajectory_reflector,
    completion_judge,
    evolver,
    skills: SkillLibrary,
    code_skills: CodeSkillLibrary,
    cp: TaskCheckpointer,
    ep: EpisodicMemory,
    mem: BoundedMemory,
    vault: CredentialVault,
    human_hub: HumanKnowledgeHub | None = None,
    neural_cfg=None,
    legacy_fast: bool = False,
) -> dict:
    tid = f"task_{idx:02d}_{slug}"
    video_path = out_dir / f"{tid}.mp4"
    pre_artifact = _artifact_snapshot(idx)
    recorder = ScreenRecorder(video_path, grab_desktop_bgr, fps=10.0)
    t0 = time.monotonic()
    recorder.start()
    status, detail, steps = "failed", "", 0
    eval_info: dict = {}
    audit_info: dict = {}
    judge_info: dict = {}
    evolution_info: dict = {}
    evidence_shot_rel = ""
    final_win = ""
    final_url = ""
    artifact_proof: dict = {}
    try:
        baidu_q = _baidu_search_query(goal) if legacy_fast else ""
        zhihu_kw = _zhihu_scroll_keyword(goal) if legacy_fast else None
        stopped = threading.Event()
        if baidu_q:
            detail, ok = _run_baidu_search(driver.desktop, baidu_q, stopped, lambda: True,
                                           lambda msg, *_a, **_kw: print(f"  [百度] {msg}", flush=True))
            if ok:
                extracted = driver._extract_foreground_text()
                detail = f"{detail}\n{extracted[:3500]}"
            status = "done" if ok else "failed"
            steps = 1
        elif zhihu_kw:
            detail, ok = _run_zhihu_scroll(driver.desktop, zhihu_kw, stopped, lambda: True,
                                           lambda msg, *_a, **_kw: print(f"  [知乎] {msg}", flush=True))
            status = "done" if ok else "failed"
            steps = 1
        else:
            print(f"  日志: {out_dir / 'logs' / tid / 'steps.jsonl'}", flush=True)
            driver.on_input = lambda ev: print(f"    {ev}", flush=True)

            ex: GuiAgentExecutor

            def _log_step(step_idx, act, ver, note, elapsed_s):
                target = act.target or act.keys or act.app_name or act.query or act.text[:24] or act.instruction[:24]
                status_str = "PASS" if ver.passed else "FAIL"
                tmap = ex.last_step_timings
                timing_str = (
                    f"{elapsed_s:.2f}s [obs={tmap.get('obs_s', 0.0):.2f}s"
                    f"(tabs={tmap.get('tabs_s', 0.0):.2f},uia={tmap.get('uia_s', 0.0):.2f},ocr={tmap.get('ocr_s', 0.0):.2f}) "
                    f"llm={tmap.get('llm_s', 0.0):.2f}s exec={tmap.get('exec_s', 0.0):.2f}s ver={tmap.get('verify_s', 0.0):.2f}s]"
                )
                brief = (note or ver.reason or "").replace("\n", " ")[:90]
                print(f"  [Step {step_idx:02d}] {act.action}({target}) -> {status_str} ({timing_str}) | {brief}", flush=True)

            inst_cfg = getattr(neural_cfg, "instinct", None)
            instinct_layer = InstinctLayer.default_desktop(
                store_path=out_dir / "conditioned_reflexes.json",
                enabled=bool(getattr(inst_cfg, "enabled", True)),
                anti_lock_enabled=bool(getattr(inst_cfg, "anti_lock_enabled", True)),
                auto_dismiss_help=bool(getattr(inst_cfg, "auto_dismiss_help", True)),
                console_click_shield=bool(getattr(inst_cfg, "console_click_shield", True)),
            )
            ex = GuiAgentExecutor(
                driver=driver,
                skills=skills,
                log_root=out_dir / "logs",
                fast_decide=fast_decide,
                deepseek_decide=deep_decide,
                decomposer=decomposer,
                code_agent_llm=code_agent_llm,
                reflector=trajectory_reflector,
                completion_judge=completion_judge,
                evolver=evolver,
                code_skills=code_skills,
                control_monitor=TrajectoryControlMonitor(),
                use_som=bool(deep_decide is not None and getattr(neural_cfg, "use_som", True)),
                strict_eval_gate=bool(getattr(neural_cfg, "strict_eval_gate", True)),
                max_eval_retries=int(getattr(neural_cfg, "max_eval_retries", 2)),
                auto_program_direct=bool(getattr(neural_cfg, "auto_program_direct", True)),
                vault=vault,
                safety=SafetyMonitor(takeover_px_threshold=10000),
                instinct=instinct_layer,
                checkpointer=cp,
                episodic=ep,
                memory=mem,
                human_hub=human_hub if bool(getattr(neural_cfg, "human_teaching_recall", True)) else None,
                on_step=_log_step,
                on_event=lambda msg: print(f"  {msg}", flush=True),
                max_steps=None,   # 不按步数判死：失败两次就升级大模型换路
            )
            res = ex.run(goal, task_id=tid, eval_checks=_eval_checks_for_task(idx) or None)
            status, detail, steps = res.status, res.result, res.steps
            eval_info = res.evaluation
            audit_info = res.safety_audit
            judge_info = res.judge_verdict
            evolution_info = res.evolution
            rs = res.route_stats or {}
            print(
                f"  [路由统计] 复杂度={res.complexity or '?'} | 程序直达={rs.get('program_direct', 0)} "
                f"| 本地模型={rs.get('local_model', 0)} | 云端拆解={rs.get('cloud_decompose', 0)} "
                f"| 云端升级={rs.get('cloud_escalate', 0)}",
                flush=True,
            )
    except Exception as exc:  # noqa: BLE001
        status, detail = "error", f"{type(exc).__name__}: {exc}"
    finally:
        # Always capture a tamper-proof live final_evidence.png BEFORE any cleanup/recorder stop!
        try:
            import cv2 as _cv2

            ev_frame = grab_desktop_bgr()
            if ev_frame is not None and ev_frame.size > 0:
                ev_dir = out_dir / "logs" / tid
                ev_dir.mkdir(parents=True, exist_ok=True)
                ev_path = ev_dir / "final_evidence.png"
                _cv2.imwrite(str(ev_path), ev_frame, [_cv2.IMWRITE_PNG_COMPRESSION, 3])
                evidence_shot_rel = str(ev_path)
            final_win = driver.active_window()
            st_end = driver.state() if hasattr(driver, "state") else {}
            final_url = str((st_end or {}).get("url") or "")
        except Exception:  # noqa: BLE001
            pass
        driver.on_input = None
        recorder.stop()
        # Post-Task-07 cleanup: pause audio & exit Bilibili fullscreen AFTER evidence & MP4 are saved
        # so video playback does not interfere with Tasks 08-20!
        if idx == 7:
            try:
                on_bili_vid = (
                    "bilibili.com/video" in final_url.casefold()
                    or ("bilibili" in final_win.casefold() and "搜索" not in final_win)
                )
                driver._press_keys("SPACE", detail="暂停视频播放")
                time.sleep(0.15)
                driver._press_keys("ESCAPE", detail="退出视频全屏")
                time.sleep(0.25)
                if on_bili_vid:
                    driver._press_keys("CTRL", "W", detail="关闭已验收的视频标签页")
                    time.sleep(0.2)
            except Exception:  # noqa: BLE001
                pass
        post_artifact = _artifact_snapshot(idx)
        if post_artifact:
            updated_in_run = (
                bool(post_artifact.get("exists"))
                and (
                    not pre_artifact.get("exists")
                    or post_artifact.get("mtime") != pre_artifact.get("mtime")
                    or post_artifact.get("size") != pre_artifact.get("size")
                )
            )
            artifact_proof = {
                "before": pre_artifact,
                "after": post_artifact,
                "updated_in_this_run": updated_in_run,
            }
    return {
        "id": idx,
        "task_id": tid,
        "goal": goal,
        "status": status,
        "steps": steps,
        "detail": detail,
        "duration_s": round(time.monotonic() - t0, 2),
        "video": str(video_path),
        "frames": recorder.frames_written,
        "final_evidence": evidence_shot_rel,
        "final_window": final_win,
        "final_url": final_url,
        "artifact_proof": artifact_proof,
        "evaluation": eval_info,
        "safety_audit": audit_info,
        "judge_verdict": judge_info,
        "evolution": evolution_info,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="一键在真实 Windows 桌面运行全部 20 个任务并录制 MP4 视频")
    ap.add_argument("--out", default="logs/real_videos", help="视频与报告输出目录")
    ap.add_argument("--tasks", default="", help="只跑指定编号（如 1,2,3）；留空跑全部 20 个")
    ap.add_argument("--goal", default="", help="只跑单条自定义指令")
    ap.add_argument("--list", action="store_true", help="列出全部 20 个任务后退出")
    ap.add_argument("--list-skills", action="store_true", help="列出全部可用技能并退出")
    ap.add_argument("--evolve", action="store_true", help="离线扫描历史运行日志并执行一轮自动自我进化（精简技能/提炼避坑规则/生成报告）")
    ap.add_argument("--no-reflect", action="store_true", help="进化时仅做 0ms 确定性蒸馏，不调云端复盘")
    ap.add_argument("--legacy-fast", action="store_true", help="百度/知乎走旧快捷脚本而非通用 GUI 执行器")
    args = ap.parse_args(argv)

    if args.list:
        for idx, slug, goal in TASKS_20:
            print(f"{idx:02d}. [{slug}] {goal}")
        return 0

    if args.list_skills:
        from autogame.gui_agent.skills import CATEGORY_LABELS
        out_dir = Path(args.out)
        lib = SkillLibrary(out_dir / "skills", seed_defaults=True)
        lib.ensure_builtin_skills(refresh_builtin=True)
        for card in lib.load_all(include_drafts=True):
            cat = CATEGORY_LABELS.get(card.category, card.category)
            print(f"- [{cat}] {card.name} ({card.status}): {card.description}")
        return 0

    if args.evolve:
        cfg = load_config("config.yaml")
        arbiter = getattr(getattr(cfg, "decision", None), "arbiter", None)
        out_dir = Path(args.out)
        skills = SkillLibrary(out_dir / "skills", seed_defaults=True)
        skills.ensure_builtin_skills(refresh_builtin=True)
        code_skills = CodeSkillLibrary(out_dir / "code_skills")
        ep = EpisodicMemory(out_dir / "episodic.json")
        mem = BoundedMemory(out_dir / "MEMORY.md")
        reflector = None if args.no_reflect else make_postmortem_reflector(getattr(arbiter, "planner", None))
        evolver = SelfEvolver(skills=skills, code_skills=code_skills, episodic=ep, memory=mem, reflector=reflector, history_dir=out_dir)
        summary = evolver.evolve_from_logs(out_dir / "logs")
        print(
            f"[离线自我进化完成] 复盘任务={summary['tasks_analyzed']} | 平均有效率={int(summary['avg_efficiency']*100)}% "
            f"| 识别冗余步={summary['total_wasted_steps']} | 报告={summary['report_path']}",
            flush=True,
        )
        for row in summary["results"]:
            print(
                f"  - {row['task_id']}: {row['raw_steps']}->{row['optimal_steps']}步 "
                f"(冗余 {len(row['wasted'])}, 新增规则 {row['lessons_added']}"
                + (f", 晋升 {row['skill_promoted']}" if row.get("skill_promoted") else "")
                + (f", 复盘: {row['reflection_summary']}" if row.get("reflection_summary") else "")
                + ")",
                flush=True,
            )
        return 0

    try:
        probe = grab_desktop_bgr()
        if probe is None or probe.size == 0:
            raise RuntimeError(last_grab_error() or "empty frame")
    except Exception as exc:  # noqa: BLE001
        print(f"[blocked] 当前会话无法截屏录屏：{exc}")
        return 2

    cfg = load_config("config.yaml")
    arbiter = getattr(getattr(cfg, "decision", None), "arbiter", None)
    deep_decide = _make_llm_decider(getattr(arbiter, "planner", None))
    # 真正启用本地决策模型（chinese-decision-0.8b /v1/decide 或本机 Ollama）！不再跳过 chinese_decision
    # 若未配置本地模型则保持 None，由 GuiAgentExecutor 直接走云端并如实计入 cloud_escalate
    fast_decide = make_local_decider(getattr(arbiter, "laya", None))
    decomposer = make_task_decomposer(getattr(arbiter, "planner", None))
    code_agent_llm = make_code_agent_caller(getattr(arbiter, "planner", None))
    trajectory_reflector = make_trajectory_reflector(getattr(arbiter, "planner", None))
    completion_judge = make_visual_completion_judge(getattr(arbiter, "planner", None))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    driver = WindowsDesktopDriver()
    skills = SkillLibrary(out_dir / "skills", seed_defaults=True)
    skills.ensure_builtin_skills(refresh_builtin=True)
    code_skills = CodeSkillLibrary(out_dir / "code_skills")
    cp = TaskCheckpointer(out_dir / "checkpoints")
    ep = EpisodicMemory(out_dir / "episodic.json")
    mem = BoundedMemory(out_dir / "MEMORY.md")
    vault = CredentialVault(out_dir / "vault.enc")
    neural_cfg = getattr(cfg, "neural", None)
    human_hub = HumanKnowledgeHub(out_dir, cfg=cfg, episodic=ep, memory=mem)
    reflector = None if args.no_reflect else make_postmortem_reflector(getattr(arbiter, "planner", None))
    evolver = SelfEvolver(
        skills=skills,
        code_skills=code_skills,
        episodic=ep,
        memory=mem,
        reflector=reflector,
        history_dir=out_dir,
        always_reflect=(not args.no_reflect) and bool(getattr(neural_cfg, "always_summarize", True)),
    )

    if args.goal:
        queue = [(0, "custom", args.goal)]
    elif args.tasks:
        wanted = {int(x.strip()) for x in args.tasks.split(",") if x.strip()}
        queue = [item for item in TASKS_20 if item[0] in wanted]
    else:
        queue = list(TASKS_20)

    results = []
    # Keep display awake & disable Windows Console QuickEdit during real desktop automation batch
    # (QuickEdit freezes all stdout writes if a mouse click ever lands inside PowerShell!)
    ctypes = __import__("ctypes")
    kernel32 = ctypes.windll.kernel32
    kernel32.SetThreadExecutionState(0x80000003)
    _stdin_h = kernel32.GetStdHandle(-10)
    _orig_con_mode = ctypes.c_uint32()
    _saved_con_mode = bool(_stdin_h and kernel32.GetConsoleMode(_stdin_h, ctypes.byref(_orig_con_mode)))
    if _saved_con_mode:
        # Clear ENABLE_QUICK_EDIT_MODE (0x0040) while preserving ENABLE_EXTENDED_FLAGS (0x0080)
        kernel32.SetConsoleMode(_stdin_h, (_orig_con_mode.value & ~0x0040) | 0x0080)
    try:
        for idx, slug, goal in queue:
            print(f"\n=== [{idx:02d}] {goal} ===")
            if grab_desktop_bgr() is None:
                reason = last_grab_error() or "桌面未解锁"
                print(f"-> [blocked] 当前无法截屏：{reason}")
                results.append({"id": idx, "task_id": f"task_{idx:02d}_{slug}", "goal": goal, "status": "blocked", "steps": 0, "detail": reason, "duration_s": 0.0, "video": "", "frames": 0})
                continue
            r = _run_one(
                idx, slug, goal,
                out_dir=out_dir, driver=driver, fast_decide=fast_decide, deep_decide=deep_decide,
                decomposer=decomposer,
                code_agent_llm=code_agent_llm,
                trajectory_reflector=trajectory_reflector,
                completion_judge=completion_judge,
                evolver=evolver,
                skills=skills, code_skills=code_skills, cp=cp, ep=ep, mem=mem, vault=vault,
                human_hub=human_hub,
                neural_cfg=neural_cfg,
                legacy_fast=args.legacy_fast,
            )
            results.append(r)
            print(f"-> status={r['status']} steps={r['steps']} frames={r['frames']} duration={r['duration_s']}s video={r['video']} detail={r['detail']}")
    finally:
        driver.close()
        if _saved_con_mode:
            kernel32.SetConsoleMode(_stdin_h, _orig_con_mode.value)
        kernel32.SetThreadExecutionState(0x80000000)

    active_skills = skills.load_all(include_drafts=False)
    all_skills = skills.load_all(include_drafts=True)
    ep_count = len(ep._load())
    mem_entries, mem_used, mem_budget = mem.stats()
    print(
        f"\n[经验沉淀汇总] 技能库: 激活 {len(active_skills)} / 草稿 {len(all_skills) - len(active_skills)} | "
        f"情景记忆: {ep_count} 条 | 长期记忆 MEMORY.md: {mem_entries} 条 ({mem_used}/{mem_budget} 字符)",
        flush=True,
    )

    (out_dir / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 20 个真实桌面任务执行与闭环证据汇总\n", "| # | 任务 | 状态 | 步数 | 耗时 | 客观验收 | 视觉终审 | 最终证据截图 |\n", "|---|---|---|---|---|---|---|---|\n"]
    ev_lines = ["# 20 任务闭环自证证据报告\n\n"]
    for r in results:
        ev = r.get("evaluation") or {}
        ev_str = ("PASS" if ev.get("passed") else "FAIL") + f" ({ev.get('passed_count', 0)}/{ev.get('total_count', 0)})" if ev else "-"
        jv = r.get("judge_verdict") or {}
        jv_str = (("PASS" if jv.get("passed") else "FAIL") + f" ({jv.get('source', '')})") if jv else "-"
        shot_p = r.get("final_evidence") or ""
        lines.append(f"| {r['id']} | {r['goal'][:22]} | {r['status']} | {r['steps']} | {r['duration_s']}s | {ev_str} | {jv_str} | {shot_p} |\n")
        ev_lines.append(f"## Task {r['id']:02d}: {r['goal']}\n")
        ev_lines.append(f"- **状态**: `{r['status']}` | **步数**: {r['steps']} | **耗时**: {r['duration_s']}s\n")
        ev_lines.append(f"- **最终窗口**: `{r.get('final_window', '')}` | **最终 URL**: `{r.get('final_url', '')}`\n")
        ev_lines.append(f"- **客观验收**: {ev_str} | **视觉终审**: {jv_str}\n")
        if jv.get("evidence"):
            ev_lines.append(f"- **视觉裁判证据**: {jv['evidence']}\n")
        if jv.get("missing_items"):
            ev_lines.append(f"- **未通过缺失项**: {'；'.join(jv['missing_items'])}\n")
        ap_info = r.get("artifact_proof") or {}
        if ap_info:
            after_ap = ap_info.get("after") or {}
            ev_lines.append(
                f"- **落盘文件实证**: `{after_ap.get('path', '')}` | exists={after_ap.get('exists')} "
                f"| 本轮新鲜写入={ap_info.get('updated_in_this_run')} | size={after_ap.get('size', 0)}"
                + (f" | A11={after_ap.get('A11')}" if "A11" in after_ap else "")
                + "\n"
            )
        ev_lines.append(f"- **最终证据图**: `{shot_p}` | **录屏**: `{r['video']}`\n")
        evo_i = r.get("evolution") or {}
        if evo_i.get("task_summary"):
            ev_lines.append(f"- **任务总结**: {evo_i['task_summary']}\n")
        if evo_i.get("optimal_strategy"):
            ev_lines.append(f"- **最优方案**: {evo_i['optimal_strategy']}\n")
        if evo_i.get("inferred_rules"):
            ev_lines.append(f"- **摸清规律**: {'；'.join(evo_i['inferred_rules'])}\n")
        if evo_i.get("summary_path"):
            ev_lines.append(f"- **复盘档案**: `{evo_i['summary_path']}`\n")
        ev_lines.append(f"- **执行结论**: {str(r.get('detail', ''))[:320]}\n\n")
    (out_dir / "summary.md").write_text("".join(lines), encoding="utf-8")
    (out_dir / "evidence_report.md").write_text("".join(ev_lines), encoding="utf-8")
    print(f"\n全部完成：共 {len(results)} 项，汇总见 {out_dir / 'summary.md'}，闭环证据见 {out_dir / 'evidence_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
