"""Natural-language Omni-Bar intent compiler (`OmniCompiler`) for the Living Neural Workbench.

Turns a single human sentence (or pasted multi-line game guide) into immediate,
reversible actions across all 3 tiers of the neural architecture without making
the user fill forms, choose categories, or hunt through settings tabs:

  - `config` : Live hot-patch of `neural.*`, `neural.instinct.*`, `decision.humanize.*`
               with exact `undo_patch` for 1-click rollback.
  - `reflex` : Extracts trigger condition + whitelisted safe hotkey (`escape`, `r`, `space`,
               `f`, `enter`, `ctrl+w`, `alt+f4`, `jiggle_mouse`) into Tier-0 `InstinctLayer`.
  - `ingest` : Automatically absorbs pasted multi-line guides / playbooks into `game-guides.json`,
               `MEMORY.md`, `EpisodicMemory`, `GameExperienceStore`, and `StrategyEvolver`.
  - `teach`  : Extracts scope + condition/action from natural Chinese/English coaching sentences
               (including inline post-task corrections) and propagates across all 3 tiers.
  - `review` : Triggers immediate universal self-evolution & `MEMORY.md` consolidation.
  - `task`   : Delegates execution requests cleanly to the desktop / assistant task pipeline.
"""
from __future__ import annotations

import re
from typing import Any, Callable

from .game_guides import read_guides, save_guide
from .human_teaching import HumanKnowledgeHub
from .server.settings import ConfigError, apply_patch, save_overlay

# Known app/game scopes for fast zero-LLM entity extraction
_KNOWN_SCOPES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("跑跑卡丁车", ("跑跑卡丁车", "卡丁车", "kart")),
    ("火炬之光", ("火炬之光", "torchlight", "tli")),
    ("九梦仙域", ("九梦仙域", "九梦")),
    ("淘宝", ("淘宝", "taobao", "天猫")),
    ("哔哩哔哩", ("哔哩哔哩", "bilibili", "b站", "B站")),
    ("微信", ("微信", "wechat")),
    ("QQ", ("qq群", "qq", "QQ")),
    ("知乎", ("知乎", "zhihu")),
    ("百度", ("百度", "baidu")),
    ("网易邮箱", ("网易邮箱", "163邮箱", "邮箱", "邮件")),
    ("VS Code", ("vs code", "vscode", "pytest")),
    ("Excel", ("excel", "表格", "工作簿")),
    ("Notepad++", ("notepad++", "记事本")),
    ("Chrome", ("chrome", "浏览器", "网页")),
    ("GitHub", ("github",)),
)

# Safe hotkey aliases mapped to InstinctLayer whitelist keys
_HOTKEY_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"(?:alt\s*\+\s*f4|强制关窗|关闭窗口)", "alt+f4"),
    (r"(?:ctrl\s*\+\s*w|关掉?标签页|关闭标签页)", "ctrl+w"),
    (r"(?:\besc(?:ape)?\b|退出键)", "escape"),
    (r"(?:微动鼠标|轻晃鼠标|晃(?:一下|动)?鼠标|防锁屏微动)", "jiggle_mouse"),
    (r"(?:空格键?|space键?)", "space"),
    (r"(?:回车键?|enter键?)", "enter"),
    (r"(?:按\s*r(?:\s*键)?|按一下\s*r|复位键)", "r"),
    (r"(?:按\s*f(?:\s*键)?|按一下\s*f)", "f"),
)

# Boolean config switches controllable by natural language
_BOOL_CONFIG_RULES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("neural.instinct.anti_lock_enabled", "云电脑防锁屏微动", ("防锁屏", "锁屏微动", "自动锁屏")),
    ("neural.instinct.auto_dismiss_help", "自动关闭误触帮助窗", ("帮助窗", "帮助页", "f1帮助", "误触帮助")),
    ("neural.instinct.console_click_shield", "控制台 QuickEdit 护盾", ("控制台护盾", "quickedit", "控制台防冻结")),
    ("neural.instinct.enabled", "脊髓本能保护层", ("脊髓本能", "本能层", "本能保护", "本能反射")),
    ("neural.always_summarize", "每轮任务必做总结", ("每轮总结", "任务总结", "自动总结", "每局总结", "必总结", "总结")),
    ("neural.human_teaching_recall", "执行前召回人工经验", ("人工经验召回", "召回经验", "经验召回")),
    ("neural.strict_eval_gate", "防假完成双门禁", ("双门禁", "视觉终审", "严格验收", "防假完成")),
    ("neural.use_som", "视觉框标注 (SoM)", ("som", "框标注", "视觉标注")),
    ("neural.auto_program_direct", "小脑 0ms 程序直达", ("程序直达", "小脑直达", "0ms直达", "零延迟直达")),
    ("neural.strategy_evolution_enabled", "多轮策略自进化", ("策略自进化", "多轮进化", "策略进化", "自进化")),
    ("neural.strategy_auto_distill", "CPU 离线蒸馏快环", ("离线蒸馏", "cpu蒸馏", "策略蒸馏")),
    ("decision.humanize.enabled", "拟人化操作节奏", ("拟人化", "拟人")),
)

_TURN_ON_RE = re.compile(r"(?:打开|开启|启用|恢复|打开一下|开一下|打开这个)")
_TURN_OFF_RE = re.compile(r"(?:关闭|关掉|禁用|停用|暂停|取消|别开|不要|别再|别)")

_TEACH_PREFIX_RE = re.compile(
    r"^(?:以后|记住|记一下|下次|注意|教(?:你|一下)?|补充(?:一下)?|纠正(?:一下)?|规则[：:]?|经验[：:]?|提示[：:]?|"
    r"不要|别点|别按|禁止|避免|遇到|碰到|如果|当|每次|凡是)"
)
_TEACH_INLINE_RE = re.compile(
    r"(?:以后要|以后别|以后不要|下次要|下次别|下次不要|一定要|千万别|千万不要|不要点|别去点|优先点击|优先选择|先.*再.*|跳过.*广告)"
)
_REFLEX_HINT_RE = re.compile(
    r"(?:本能|条件反射|秒按|立刻按|自动按|直接按|反射|快捷键|晃(?:一下|动)?鼠标|微动鼠标)"
)
_REVIEW_RE = re.compile(
    r"^(?:立即|马上|现在)?(?:复盘|自进化|学习复盘|整理记忆|总结(?:刚才|一下|历史)?(?:任务|日志)?|触发学习|开始学习)[。！!？?]*$"
)
_LEARN_WEB_RE = re.compile(
    r"^(?:网上|联网|去网上|自动)(?:学习|学一下|抓|搜并学|搜集)(?:一下)?\s*(.+?)(?:的)?(?:攻略|玩法|经验|技巧)?[。！!？?]*$"
)
_PACK_RE = re.compile(
    r"^(?:一键\s*)?(?:打包|导出|生成)(?:\s*一下)?(?:\s*j1900)?(?:\s*便携)?\s*(?:大脑|经验包|大脑包)[。！!？?]*$",
    re.I,
)
_LOOP_TASKS_RE = re.compile(
    r"^(?:循环|批量)(?:刷|跑|测试)(?:任务|基准)?\s*([0-9,\s，]+)(?:\s*(?:跑|循环)?\s*(\d+)\s*轮)?$"
)


def _get_nested(obj: Any, dotted: str) -> Any:
    cur = obj
    for part in dotted.split("."):
        cur = getattr(cur, part, None)
        if cur is None:
            return None
    return cur


def _set_nested_dict(dotted: str, value: Any) -> dict[str, Any]:
    parts = dotted.split(".")
    out: dict[str, Any] = {}
    cur = out
    for p in parts[:-1]:
        nxt: dict[str, Any] = {}
        cur[p] = nxt
        cur = nxt
    cur[parts[-1]] = value
    return out


def detect_scope(text: str, *, fallback: str = "通用", extra_guides: dict[str, str] | None = None) -> str:
    """Infer target game/app scope from natural text or existing saved guide names."""
    raw = str(text or "").strip()
    if not raw:
        return fallback or "通用"

    # Explicit bracket prefix: 【跑跑卡丁车】... or [淘宝] ...
    m_brk = re.match(r"^[【\[]([^】\]]{1,30})[】\]]", raw)
    if m_brk:
        return m_brk.group(1).strip()

    low = raw.casefold()
    # Match user's own saved game guides first (longest match wins)
    if extra_guides:
        matches = [k for k in extra_guides if k != "通用" and k.casefold() in low]
        if matches:
            return max(matches, key=len)

    for canonical, aliases in _KNOWN_SCOPES:
        if any(a.casefold() in low for a in aliases):
            return canonical

    # Pattern: "<X>攻略：" or "玩<X>时"
    m_g = re.match(r"^(?:玩|打|在)?([\u4e00-\u9fffA-Za-z0-9_+]{2,14})(?:攻略|玩法|里|中|的时候|时)", raw)
    if m_g:
        cand = m_g.group(1).strip()
        if cand not in ("以后", "下次", "遇到", "如果", "每次", "这个", "那个", "任务", "游戏", "电脑", "页面"):
            return cand

    return fallback or "通用"


def _extract_hotkey(text: str) -> str:
    low = str(text or "").casefold()
    for pat, key in _HOTKEY_PATTERNS:
        if re.search(pat, low, re.I):
            return key
    return ""


def _parse_config_intent(text: str) -> tuple[str, str, Any] | None:
    """Return `(dotted_path, label, new_value)` if text is a live config change command."""
    s = str(text or "").strip()
    low = s.casefold()

    # Numeric threshold intents
    m_hp = re.search(r"(?:血量|hp|急救).*?(?:改到|设为|调到|调成|阈值|为|到)\s*(\d+(?:\.\d+)?)\s*(%?)", low)
    if m_hp:
        val = float(m_hp.group(1))
        if m_hp.group(2) == "%" or val > 1.0:
            val = round(val / 100.0, 3)
        return ("neural.instinct.game_hp_threshold", "游戏急救血量阈值", val)

    m_stuck = re.search(r"(?:卡墙|卡死|停滞|脱困).*?(?:改到|设为|调到|调成|阈值|为|到)\s*(\d+(?:\.\d+)?)\s*(?:秒|s)?", low)
    if m_stuck:
        return ("neural.instinct.game_stuck_seconds", "游戏卡墙复位时长", float(m_stuck.group(1)))

    m_retry = re.search(r"(?:验收)?重试.*?(?:改到|设为|调到|调成|上限|为|到)\s*(\d+)\s*次?", low)
    if m_retry:
        return ("neural.max_eval_retries", "验收失败重试上限", int(m_retry.group(1)))

    # Boolean toggle intents (only short/direct commands so teaching notes don't false-trigger!)
    if len(s) <= 36:
        want_off = bool(_TURN_OFF_RE.search(s))
        want_on = bool(_TURN_ON_RE.search(s))
        if want_off != want_on:
            target_val = want_on
            for dotted, label, kws in _BOOL_CONFIG_RULES:
                if any(k in low for k in kws):
                    return (dotted, label, target_val)
    return None


def _split_when_todo(text: str, *, context_goal: str = "") -> tuple[str, str]:
    """Split a natural teaching sentence into `(when, todo)` cleanly."""
    clean = re.sub(r"^(?:以后|记住|记一下|下次|注意|教你|教一下|补充一下|补充|纠正一下|纠正)[，,:：\s]*", "", text.strip())
    # Conditional split: 当/遇到/如果 <when> 就/则/应该/请/立刻/秒/直接 <todo>
    m = re.match(
        r"^(?:当|遇到|碰到|如果|一旦|只要|看到|发现)?\s*(.{2,80}?)\s*(?:的时候|时)?\s*[，, ]*\s*(?:就|则|应该|请|立刻|马上|秒|直接|优先|必须|先)(.+)$",
        clean,
    )
    if m and len(m.group(1).strip()) >= 2 and len(m.group(2).strip()) >= 2:
        when_part = m.group(1).strip(" ，,：:")
        todo_part = m.group(2).strip(" ，,：:")
        return when_part, todo_part

    if context_goal:
        return f"执行「{context_goal[:48]}」时", clean or text.strip()
    return "常规执行与决策时", clean or text.strip()


def classify_intent(
    text: str,
    *,
    mode: str = "auto",
    scope: str = "",
    extra_guides: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Fast (<1ms) intent classification preview used by both backend and UI hints."""
    raw = str(text or "").strip()
    if not raw:
        return {"intent": "empty", "scope": scope or "通用", "label": "输入一句话"}

    resolved_scope = scope.strip() if scope.strip() else detect_scope(raw, extra_guides=extra_guides)
    forced = str(mode or "auto").strip().lower()
    if forced in ("teach", "reflex", "config", "ingest", "task", "review"):
        key = _extract_hotkey(raw) if forced == "reflex" else ""
        return {
            "intent": forced,
            "scope": resolved_scope,
            "hotkey": key,
            "label": {
                "teach": f"教经验 · {resolved_scope}",
                "reflex": f"设本能 · {key or '安全键'}",
                "config": "修改配置",
                "ingest": f"吸收攻略 · {resolved_scope}",
                "task": "执行任务",
                "review": "复盘学习",
            }[forced],
        }

    # 1. Multi-line / long pasted guide -> ingest
    if raw.count("\n") >= 2 or len(raw) >= 120:
        return {"intent": "ingest", "scope": resolved_scope, "label": f"整段吸收 · {resolved_scope}"}

    # 2. Immediate review / self-evolution trigger
    if _REVIEW_RE.fullmatch(raw):
        return {"intent": "review", "scope": resolved_scope, "label": "复盘并整理记忆"}

    # 2b. Online auto-study / J1900 brain pack / looped benchmark run
    m_web = _LEARN_WEB_RE.fullmatch(raw)
    if m_web:
        topic = m_web.group(1).strip()
        return {"intent": "learn_web", "scope": topic or resolved_scope, "topic": topic, "label": f"联网学攻略 · {topic or resolved_scope}"}
    if _PACK_RE.fullmatch(raw):
        return {"intent": "pack", "scope": "J1900", "label": "打包 J1900 大脑包"}
    m_loop = _LOOP_TASKS_RE.fullmatch(raw)
    if m_loop:
        tasks_csv = re.sub(r"[\s，]+", ",", m_loop.group(1).strip()).strip(",")
        rounds = int(m_loop.group(2) or 1)
        return {"intent": "run_batch", "scope": "批量修炼", "tasks": tasks_csv, "rounds": rounds, "label": f"后台循环修炼 [{tasks_csv}] ×{rounds}轮"}

    # 3. Live config command
    cfg_hit = _parse_config_intent(raw)
    if cfg_hit is not None:
        _, label, val = cfg_hit
        val_txt = ("开启" if val else "关闭") if isinstance(val, bool) else str(val)
        return {"intent": "config", "scope": "配置", "label": f"改配置 · {label} → {val_txt}"}

    # 4. Conditioned spinal reflex
    hk = _extract_hotkey(raw)
    if hk and (_REFLEX_HINT_RE.search(raw) or _TEACH_PREFIX_RE.search(raw)):
        return {"intent": "reflex", "scope": resolved_scope, "hotkey": hk, "label": f"脊髓本能 · {hk}"}

    # 5. Experience teaching / correction
    if _TEACH_PREFIX_RE.search(raw) or _TEACH_INLINE_RE.search(raw):
        return {"intent": "teach", "scope": resolved_scope, "label": f"教经验 · {resolved_scope}"}

    # 6. Default: execute task / ask assistant
    return {"intent": "task", "scope": resolved_scope, "label": "执行指令"}


def execute_omni(
    text: str,
    *,
    cfg: Any,
    config_path: str = "",
    human_hub: HumanKnowledgeHub,
    skill_lib_fn: Callable[[], Any] | None = None,
    task_runner: Callable[[str], dict[str, Any]] | None = None,
    mode: str = "auto",
    scope: str = "",
    context_goal: str = "",
) -> dict[str, Any]:
    """Compile and execute a single natural-language Omni-Bar command."""
    raw = str(text or "").strip()
    if not raw:
        raise ValueError("请输入一句话（任务指令、经验规则、本能快捷键或配置开关）")

    guides = read_guides()
    cls = classify_intent(raw, mode=mode, scope=scope, extra_guides=guides)
    intent = cls["intent"]
    sc = cls["scope"]

    # ---------------- 1. Live Config Change ----------------
    if intent == "config":
        hit = _parse_config_intent(raw)
        if hit is None:
            raise ValueError("没识别出具体的配置项，试试说「关掉防锁屏」「开启每轮总结」或「急救血量改到 35%」")
        dotted, label, new_val = hit
        old_val = _get_nested(cfg, dotted)
        patch = _set_nested_dict(dotted, new_val)
        undo_patch = _set_nested_dict(dotted, old_val) if old_val is not None else None
        try:
            res = apply_patch(cfg, patch)
        except ConfigError as exc:
            raise ValueError(str(exc)) from exc
        saved = ""
        if config_path:
            try:
                saved = save_overlay(config_path, patch)
            except OSError:
                pass
        val_txt = ("已开启" if new_val else "已关闭") if isinstance(new_val, bool) else f"已设为 {new_val}"
        return {
            "ok": True,
            "intent": "config",
            "scope": "配置",
            "message": f"配置热生效：{label}{val_txt}",
            "detail": f"字段 `{dotted}` 已原地生效" + ("并写入 config.runtime.yaml" if saved else ""),
            "patch": patch,
            "changed": res.get("changed", []),
            "undo": {"kind": "config_patch", "patch": undo_patch} if undo_patch is not None else None,
        }

    # ---------------- 2. Multi-line Guide / Playbook Ingestion ----------------
    if intent == "ingest":
        lines = [
            re.sub(r"^[-*•\d.、)\s]+", "", ln).strip()
            for ln in re.split(r"[\r\n]+", raw)
            if len(ln.strip()) >= 2
        ]
        if not lines:
            raise ValueError("粘贴内容为空，无法吸收")
        prev = str(guides.get(sc) or "").strip()
        combined = f"{prev}\n{raw}".strip() if prev else raw
        if len(combined) > 3000:
            combined = combined[-3000:]
        save_guide(sc, combined)
        sync_res = human_hub.sync_game_guide(sc, combined)
        # Also create concise structured notes for top actionable lines (up to 4)
        created_ids: list[str] = []
        for ln in lines[:4]:
            w, t = _split_when_todo(ln, context_goal=context_goal)
            nr = human_hub.add_or_update_note(w, t, scope=sc, kind="supplement", source="omni_ingest")
            nid = (nr.get("note") or {}).get("id")
            if nid:
                created_ids.append(str(nid))
        return {
            "ok": True,
            "intent": "ingest",
            "scope": sc,
            "message": f"已整段吸收到「{sc}」（共 {len(lines)} 条要点），已同步三层知识库",
            "detail": "已更新：" + "、".join(sync_res.get("propagated") or []),
            "clauses": len(lines),
            "created_note_ids": created_ids,
            "undo": {"kind": "delete_notes", "ids": created_ids} if created_ids else None,
        }

    # ---------------- 3. Conditioned Spinal Reflex (<2ms) ----------------
    if intent == "reflex":
        hk = cls.get("hotkey") or _extract_hotkey(raw)
        if not hk:
            # Check if user explicitly named an unsafe key so we give a clear safety reason
            m_any = re.search(r"(?:按|按键|快捷键)\s*([A-Za-z0-9_+]+)", raw, re.I)
            hk = m_any.group(1).lower() if m_any else ""
        if not hk:
            raise ValueError("请说明要绑定的安全快捷键（如 Esc、R、Space、Alt+F4、Ctrl+W 或 轻晃鼠标）")
        w, t = _split_when_todo(raw, context_goal=context_goal)
        res = human_hub.add_or_update_note(
            w,
            t,
            scope=sc,
            kind="instinct",
            promote_instinct=True,
            instinct_keys=hk,
            source="omni_reflex",
        )
        nid = (res.get("note") or {}).get("id", "")
        promoted = bool(res.get("instinct_promoted"))
        msg = (
            f"已固化脊髓本能 [{sc}]：遇到「{w}」→ 瞬时执行 `{hk}`（<2ms）"
            if promoted
            else f"已记录到大脑经验库，但本能层未固化：{res.get('instinct_message')}"
        )
        return {
            "ok": True,
            "intent": "reflex",
            "scope": sc,
            "instinct_promoted": promoted,
            "instinct_message": res.get("instinct_message", ""),
            "message": msg,
            "detail": "同步目标：" + "、".join(res.get("propagated") or []),
            "note": res.get("note"),
            "undo": {"kind": "delete_note", "id": nid} if nid else None,
        }

    # ---------------- 4. Universal Self-Evolution Review ----------------
    if intent == "review":
        from .gui_agent import CodeSkillLibrary, SelfEvolver

        skills = skill_lib_fn() if callable(skill_lib_fn) else None
        ev = SelfEvolver(
            skills=skills,
            code_skills=CodeSkillLibrary(human_hub.root_dir / "code_skills"),
            episodic=human_hub.episodic,
            memory=human_hub.memory,
            reflector=None,
            history_dir=human_hub.root_dir,
            always_reflect=False,
        )
        removed, mem_msg = human_hub.memory.consolidate()
        logs_dir = human_hub.root_dir / "logs"
        evo_res = ev.evolve_from_logs(logs_dir) if logs_dir.exists() else {"tasks_analyzed": 0, "avg_efficiency": 0.0}
        return {
            "ok": True,
            "intent": "review",
            "scope": "全局",
            "message": f"复盘完成：分析 {evo_res.get('tasks_analyzed', 0)} 个任务，{mem_msg}",
            "detail": f"平均有效率 {int(float(evo_res.get('avg_efficiency', 0.0)) * 100)}%，清理冗余记忆 {removed} 条",
            "evolution": evo_res,
            "undo": None,
        }

    # ---------------- 5. Experience Teaching / Post-Task Correction ----------------
    if intent == "teach":
        w, t = _split_when_todo(raw, context_goal=context_goal)
        res = human_hub.add_or_update_note(
            w,
            t,
            scope=sc,
            kind="supplement" if context_goal else "experience",
            source="omni_correct" if context_goal else "omni_teach",
        )
        nid = (res.get("note") or {}).get("id", "")
        tag = "纠偏已生效" if context_goal else "已学会新经验"
        return {
            "ok": True,
            "intent": "teach",
            "scope": sc,
            "message": f"{tag} [{sc}]：当「{w}」→ {t}",
            "detail": "已同步：" + "、".join(res.get("propagated") or []),
            "note": res.get("note"),
            "undo": {"kind": "delete_note", "id": nid} if nid else None,
        }

    # ---------------- 6. Execute Task / Assistant Command ----------------
    if callable(task_runner):
        tr = task_runner(raw)
        return {
            "ok": bool(tr.get("ok", True)),
            "intent": "task",
            "scope": sc,
            "message": str(tr.get("message") or tr.get("reply") or "指令已下发"),
            "detail": str(tr.get("detail") or ""),
            "task_result": tr,
            "undo": None,
        }

    return {
        "ok": True,
        "intent": "task",
        "scope": sc,
        "message": f"已识别为执行指令：{raw}",
        "detail": "",
        "undo": None,
    }
