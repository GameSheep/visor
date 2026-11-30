"""Hierarchical 3-tier task routing: Program Direct (0ms) -> Local Decision Model (ms) -> Cloud Big Model.

Design matching the user's latency-first architecture:
1. Analyze task complexity upfront (0ms pure Python):
   - trivial : Pure deterministic local query/tool (time, system status, disk, Wi-Fi, calc, doc read,
               table stats, file find, game presets/HUD) -> program executes directly, 0 LLM calls.
   - simple  : Single-stage interactive task -> program gathers observations & builds concrete
               candidate actions -> local decision model (`chinese-decision-0.8b` via `/v1/decide`
               or local Ollama) chooses in milliseconds -> escalate to cloud only when uncertain/failed.
   - complex : Multi-app or multi-stage chained task -> call cloud big model ONCE to decompose into
               fine-grained atomic sub-steps -> execute each sub-step via program + local model,
               escalating back to cloud only on failure or free-form synthesis.
"""
from __future__ import annotations

import difflib
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal
from urllib.parse import quote, unquote

from ..decision.llm_client import achat, aselect_action, chat, extract_json, select_action
from .actions import AgentAction
from .codeact import should_prefer_codeact
from .skills import SkillLibrary

log = logging.getLogger(__name__)

ComplexityTier = Literal["trivial", "simple", "complex"]

_CHAIN_MARKERS = (
    "然后", "接着", "之后", "再把", "放到", "复制到", "写入", "保存到",
    "并且", "并把", "并发送", "并返回", "再点击", "直到", "如果", "否则",
    "整理出来", "汇总到", "导出到",
)

_APP_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("chrome", ("chrome", "浏览器", "网页", "百度", "知乎", "b站", "bilibili", "github", "淘宝", "nodeseek", "京东", "网站", "站点", "镜像站")),
    ("notepad++", ("notepad++",)),
    ("notepad", ("记事本", "notepad")),
    ("qq", ("qq", "qq群")),
    ("wechat", ("微信", "wechat", "文件传输助手")),
    ("dingtalk", ("钉钉", "dingtalk")),
    ("feishu", ("飞书", "feishu")),
    ("mail", ("邮箱", "邮件", "outlook", "foxmail", "gmail", "网易邮箱")),
    ("explorer", ("资源管理器", "文件夹", "桌面文件", "下载文件夹", "移动")),
    ("excel", ("excel", "表格", "xlsx", "单元格")),
    ("word", ("word", "docx", "wps")),
    ("powerpoint", ("ppt", "pptx", "幻灯片")),
    ("code", ("vs code", "vscode", "pytest", "终端")),
    ("game", ("打游戏", "玩游戏", "刷图", "副本", "boss", "火炬之光", "黑神话", "原神", "星穹铁道", "steam", "wegame", "九梦仙域")),
    ("settings", ("系统设置", "ms-settings")),
)


@dataclass
class SubStep:
    desc: str
    action: dict[str, Any] | None = None


@dataclass
class ComplexityResult:
    tier: ComplexityTier
    reason: str
    direct_actions: list[AgentAction] = field(default_factory=list)
    detected_apps: list[str] = field(default_factory=list)
    signals: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "reason": self.reason,
            "direct_actions": [a.model_dump() for a in self.direct_actions],
            "detected_apps": list(self.detected_apps),
            "signals": list(self.signals),
        }


def _detect_apps(goal: str) -> list[str]:
    low = goal.casefold()
    found: list[str] = []
    for app_id, kws in _APP_GROUPS:
        if any(k in low for k in kws):
            # Avoid counting both notepad and notepad++ separately
            if app_id == "notepad" and "notepad++" in found:
                continue
            found.append(app_id)
    return found


def _trivial_direct_actions(goal: str) -> tuple[list[AgentAction], str] | None:
    """Detect zero-ambiguity tasks that Python can satisfy directly in milliseconds."""
    g = goal.strip()
    low = g.casefold()

    # If the goal asks for multi-step chaining or sending to a third party (e.g. "查C盘空间然后发给老板"), do NOT treat as trivial.
    # Note: "把结果发给我" / "告诉我" simply means returning the answer to the user directly.
    if (
        any(m in g for m in ("然后", "接着", "放到", "写入", "保存到", "打开系统设置", "发到微信", "发到qq", "发邮件"))
        or re.search(r"发给(?!我)", g)
    ):
        return None

    # 1. Time / date
    if re.search(r"(现在几点|几点了|看时间|查时间|当前时间|今天几号|今天星期几|今天礼拜几|什么日期)", g):
        return [AgentAction(action="system_info", query="time", confidence=0.99)], "纯时间查询：程序直达 system_info(time)"

    # 2. Disk / Memory / CPU / Network / Processes / Overview / Clipboard
    m_drive = re.search(r"([A-Za-z])\s*盘.*(?:空间|剩|容量)", g)
    if m_drive or re.search(r"(磁盘空间|硬盘空间|存储空间|可用空间)", g):
        q = f"{m_drive.group(1).upper()}盘" if m_drive else "disk"
        return [AgentAction(action="system_info", query=q, confidence=0.99)], f"磁盘空间查询：程序直达 system_info({q})"
    if re.search(r"(内存占用|内存还剩|查.*内存|看.*内存)", g) and len(g) <= 22:
        return [AgentAction(action="system_info", query="memory", confidence=0.99)], "内存查询：程序直达 system_info(memory)"
    if re.search(r"(cpu|处理器).*(占用|负载|使用率|状态)", low) and len(g) <= 24:
        return [AgentAction(action="system_info", query="cpu", confidence=0.99)], "CPU 查询：程序直达 system_info(cpu)"
    if re.search(r"(wi-?fi|无线网|本机\s*ip|ip地址|网络状态)", low) and "设置" not in g and len(g) <= 26:
        return [AgentAction(action="system_info", query="network", confidence=0.99)], "网络/Wi-Fi 查询：程序直达 system_info(network)"
    if re.search(r"(查系统|系统状态|电脑状态|电脑配置|系统信息|电脑体检)", g) and len(g) <= 24:
        return [AgentAction(action="system_info", query="overview", confidence=0.99)], "系统体检：程序直达 system_info(overview)"
    if re.search(r"(哪些进程|后台程序|谁占内存|查进程)", g) and len(g) <= 24:
        return [AgentAction(action="system_info", query="processes", confidence=0.99)], "进程查询：程序直达 system_info(processes)"
    if re.search(r"(剪贴板|刚复制的|粘贴板)", g) and not any(k in g for k in ("翻译", "发给", "写进")):
        return [AgentAction(action="system_info", query="clipboard", confidence=0.98)], "剪贴板读取：程序直达 system_info(clipboard)"

    # 3. Arithmetic calculation
    m_calc = re.fullmatch(r"(?:请|帮我)?(?:算一下|帮我算|计算一下|计算)\s*[：:]?\s*([0-9(（+\-].+?)[？?。！!]?", g)
    if m_calc:
        return [AgentAction(action="office_tool", scope="calc", query=m_calc.group(1), confidence=0.99)], "数学核算：程序直达 office_tool(calc)"

    # 4. Game presets / running games / HUD
    if re.search(r"(游戏方案|游戏预设|支持哪些游戏)", g) and len(g) <= 22:
        return [AgentAction(action="game_hud", scope="presets", confidence=0.99)], "游戏方案查询：程序直达 game_hud(presets)"
    if re.search(r"(检测游戏|正在玩什么游戏|开了什么游戏)", g) and len(g) <= 22:
        return [AgentAction(action="game_hud", scope="detect_games", confidence=0.98)], "游戏检测：程序直达 game_hud(detect_games)"

    # 5. Direct file search / doc read / table analysis when path/keyword is explicit
    m_tbl = re.fullmatch(r"(?:请|帮我)?(?:分析|统计)(?:一下)?(?:表格|报表|excel|csv)\s*[：:]?\s*(.+?)[。！!？?]?", g, re.I)
    if m_tbl:
        return [AgentAction(action="office_tool", scope="analyze_table", target=m_tbl.group(1).strip(), confidence=0.98)], "表格分析：程序直达 office_tool(analyze_table)"

    m_doc = re.fullmatch(r"(?:请|帮我)?(?:读取|读一下|读)(?:文档|文件)\s*[：:]?\s*(.+?)[。！!？?]?", g)
    if m_doc:
        return [AgentAction(action="office_tool", scope="read_doc", target=m_doc.group(1).strip(), confidence=0.98)], "文档读取：程序直达 office_tool(read_doc)"

    return None


def analyze_complexity(goal: str, skills: SkillLibrary | None = None) -> ComplexityResult:
    """Analyze a natural-language task in <1ms and assign tier: trivial / simple / complex."""
    g = str(goal or "").strip()
    apps = _detect_apps(g)
    signals: list[str] = []

    trivial = _trivial_direct_actions(g)
    if trivial is not None:
        acts, why = trivial
        return ComplexityResult(tier="trivial", reason=why, direct_actions=acts, detected_apps=apps, signals=["direct_tool"])

    # Zero-parameter runnable skill match counts as trivial (program executes steps directly)
    if skills is not None:
        matched = skills.match(g, threshold=0.45)
        if matched:
            card, score = matched[0]
            try:
                steps = card.render_steps()
                if steps:
                    return ComplexityResult(
                        tier="trivial",
                        reason=f"直接命中零参数技能 {card.name} (匹配度 {score:.2f})",
                        direct_actions=steps,
                        detected_apps=apps,
                        signals=[f"skill:{card.name}"],
                    )
            except ValueError:
                pass

    chain_hits = [m for m in _CHAIN_MARKERS if m in g]
    if chain_hits:
        signals.append(f"多阶段连接词:{','.join(chain_hits[:3])}")
    if len(apps) >= 2:
        signals.append(f"跨应用协作:{'+'.join(apps)}")
    if re.search(r"前\s*\d+\s*[条个篇名]|按.+排序|总结成\s*\d+\s*条|对比|并(?:保存|发送|写入|放到|全屏|汇总)", g):
        signals.append("复合数据加工/多动作要求")
    if len(g) >= 34 and (chain_hits or len(apps) >= 1):
        signals.append("长指令多约束")

    # Complex if >= 2 apps, OR >= 2 complexity signals, OR explicit multi-stage chaining
    if len(apps) >= 2 or len(signals) >= 2 or (chain_hits and len(g) >= 10):
        return ComplexityResult(
            tier="complex",
            reason="复杂多步任务（" + "；".join(signals) + "）→ 先由大模型拆分为原子步骤，再交程序+本地模型推进",
            detected_apps=apps,
            signals=signals,
        )

    return ComplexityResult(
        tier="simple",
        reason="单阶段常规任务 → 程序采集现场并生成候选，优先本地模型毫秒级决策，不确定再升大模型",
        detected_apps=apps,
        signals=signals or ["single_stage"],
    )


# ---------------------------------------------------------------- Candidate Generator for Local Decision Model

_UI_NOISE_KW_RE = re.compile(
    r"^(?:框|图标|按钮|栏|页|功能|结果|列表|区域|位置|内容|文字|元素|关键词|关键字|网站|网页|标签|输入|搜索)"
    r"|(?:搜索框|输入框|查找框|搜索图标|或搜索|中输入|关键词|关键字|搜索功能|的搜索)"
)

_SITE_TARGETS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("baidu.com", "https://www.baidu.com", ("baidu", "百度")),
    ("nodeseek.com", "https://www.nodeseek.com", ("nodeseek",)),
    ("zhihu.com", "https://www.zhihu.com", ("zhihu", "知乎")),
    ("bilibili.com", "https://www.bilibili.com", ("bilibili", "b站", "哔哩哔哩")),
    ("taobao.com", "https://www.taobao.com", ("taobao", "淘宝")),
    ("jd.com", "https://www.jd.com", ("jd.com", "京东")),
    ("github.com", "https://github.com", ("github",)),
    ("mail.163.com", "https://mail.163.com", ("mail.163", "网易邮箱", "163邮箱")),
    ("mail.google.com", "https://mail.google.com", ("gmail", "mail.google")),
)


def fuzzy_text_score(query: str, candidate: str) -> float:
    """Intersection-first fuzzy match score in [0.0, 1.0] for natural human text vs UI/OCR text.

    Handles:
    - Case-insensitive exact / substring match ("nodeseek" vs "NodeSeek-搜索")
    - ASCII token intersection ("cloudcone" vs "出CloudCone年付鸡")
    - CJK character intersection ("繁华云" vs "繁花云|下一站" -> 2/3 = 0.67)
    - Sequence similarity for OCR typos ("繁花云" vs "花云]下一站")
    """
    q = str(query or "").strip().casefold()
    c = str(candidate or "").strip().casefold()
    if not q or not c:
        return 0.0
    if q == c:
        return 1.0
    if q in c:
        return 0.95
    if len(c) >= 2 and c in q:
        return 0.88

    best = 0.0
    q_en = set(re.findall(r"[a-z0-9]{2,}", q))
    c_en = set(re.findall(r"[a-z0-9]{2,}", c))
    if q_en and c_en:
        hit_en = sum(1 for tok in q_en if any(tok in ct or ct in tok for ct in c_en))
        best = max(best, 0.90 * (hit_en / len(q_en)))

    q_zh = set(re.findall(r"[\u4e00-\u9fff]", q))
    c_zh = set(re.findall(r"[\u4e00-\u9fff]", c))
    if len(q_zh) >= 2 and c_zh:
        best = max(best, len(q_zh & c_zh) / len(q_zh))

    c_head = re.split(r"[|｜\-—（(\[]", c, maxsplit=1)[0].strip() or c
    if len(q) <= 24 and len(c_head) <= 28:
        best = max(best, difflib.SequenceMatcher(None, q, c_head).ratio())
    return round(min(1.0, best), 3)


def _target_site_for_goal(goal: str) -> tuple[str, str, tuple[str, ...]] | None:
    low = str(goal or "").casefold()
    for domain, home_url, aliases in _SITE_TARGETS:
        if any(a in low for a in aliases):
            return domain, home_url, aliases
    return None


def _extract_chat_target(goal: str) -> str:
    text = str(goal or "").strip()
    for pat in (
        r"(?:qq群|微信群|群聊|群|好友|联系人)\s*[，,：:「“\"'\s]*([^\s，,。：:；;「」“”\"'的]{2,18})",
        r"(?:给|找|联系)\s*([^\s，,。：:；;「」“”\"'发]{2,14})(?:发|回|看)",
    ):
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            cand = re.sub(r"(?:的最新消息|最新消息|消息|群聊|一下)$", "", m.group(1)).strip()
            if len(cand) >= 2 and cand not in ("一下", "一个", "微信", "群里", "里面"):
                return cand
    return ""


def _clean_extracted_keyword(raw: str) -> str:
    tok = raw.strip().strip("：:「」“”\"' ")
    tok = re.split(r"[，,。；;！!？?]", tok, maxsplit=1)[0].strip()
    tok = re.sub(r"\s*(?:进行搜索|并.*|然后.*|接着.*|按销量.*|放到.*|写入.*|保存.*|返回.*|吗|呢)$", "", tok).strip()
    tok = re.sub(r"(?:的帖子|的内容|的结果|的教程)$", "", tok).strip()
    if len(tok) < 2 or _UI_NOISE_KW_RE.search(tok):
        return ""
    return tok


def _extract_quoted_or_keyword(goal: str) -> str:
    """Extract the ACTUAL search/input keyword from user goal while rejecting UI element descriptions."""
    text = str(goal or "").strip()
    if not text:
        return ""
    patterns = (
        # 1. Explicit "关键词 / 关键字 X" (highest priority — handles "通过 关键词 CloudCone 进行搜索")
        r"(?:关键词|关键字)\s*[：:「“\"']?\s*([A-Za-z0-9_.\-+]+(?:\s+[A-Za-z0-9_.\-+]+)?|[\u4e00-\u9fffA-Za-z0-9_.\-+ ]{2,28})",
        # 2. Explicitly quoted string
        r"[「“\"]([^」”\"\n]{2,28})[」”\"]",
        # 3. Verb + query, strictly rejecting UI nouns like 搜索框 / 搜索图标 / 搜索功能 / 输入关键词
        r"(?:搜一下|搜索|查找|查一下|输入|写入)(?!框|图标|按钮|功能|结果|栏|页|词|关键|内容|文字)\s*[：:「“\"']?\s*([A-Za-z0-9_.\-+\u4e00-\u9fff ]{2,32})",
        # 4. Mail/bill sender or subject (e.g. "查看最近一封来自阿里云的账单邮件金额" -> "阿里云")
        r"(?:来自|关于)\s*([A-Za-z0-9\u4e00-\u9fff]{2,14})(?:的(?:账单|邮件|通知|验证码|发票))",
    )
    for pat in patterns:
        for m in re.finditer(pat, text):
            cleaned = _clean_extracted_keyword(m.group(1))
            if cleaned:
                return cleaned
    return ""


def _parse_obs_items(obs_list: list[str]) -> dict[str, Any]:
    """Parse structured observation strings emitted by WindowsDesktopDriver.observe_elements()."""
    info: dict[str, Any] = {
        "fg_exe": "",
        "fg_title": "",
        "url": "",
        "tabs": [],
        "inputs": [],
        "focused_inputs": [],
        "input_coords": {},
        "links": [],
        "links_body": [],
        "link_coords": {},
        "questions": [],
        "ocr": [],
        "ocr_body": [],
        "ocr_coords": {},
        "qq_chats": [],
        "qq_header": "",
    }
    raw_links: list[tuple[str, int, int]] = []
    raw_ocr: list[tuple[str, int, int]] = []
    for line in obs_list:
        if line.startswith("前台窗口:"):
            m = re.match(r"前台窗口:\s*([^\s(]+)\s*\((.*)\)", line)
            if m:
                info["fg_exe"], info["fg_title"] = m.group(1).strip().casefold(), m.group(2).strip()
        elif line.startswith("当前网页URL:"):
            info["url"] = line.split(":", 1)[1].strip()
        elif "标签页" in line and ":" in line:
            body = line.split(":", 1)[1].strip()
            for seg in body.split(" | "):
                cleaned = re.sub(r"^\[\d+\]", "", seg).strip()
                if cleaned:
                    info["tabs"].append(cleaned)
        elif line.startswith("网页输入框:"):
            for seg in line.split(":", 1)[1].split(" | "):
                is_focused = "[已聚焦]" in seg
                coord_m = re.search(r"@\((\d+),(\d+)\)", seg)
                name = seg.split("[", 1)[0].split("@(", 1)[0].strip()
                if name:
                    info["inputs"].append(name)
                    if is_focused:
                        info["focused_inputs"].append(name)
                    if coord_m:
                        info["input_coords"][name] = (int(coord_m.group(1)), int(coord_m.group(2)))
        elif line.startswith("网页可见链接:"):
            for seg in line.split(":", 1)[1].split(" | "):
                coord_m = re.search(r"@\((\d+),(\d+)\)", seg)
                name = seg.split("@(", 1)[0].strip()
                if name:
                    cx, cy = (int(coord_m.group(1)), int(coord_m.group(2))) if coord_m else (0, 0)
                    info["links"].append(name)
                    raw_links.append((name, cx, cy))
                    if coord_m:
                        info["link_coords"][name] = (cx, cy)
        elif line.startswith("网页可见问题:"):
            for seg in line.split(":", 1)[1].split(" | "):
                q = seg.strip()
                if q:
                    info["questions"].append(q)
        elif line.startswith("QQ左侧会话列表"):
            body = line.split(": ", 1)[-1]
            for seg in body.split(" | "):
                name = seg.split("@(", 1)[0].strip()
                if name:
                    info["qq_chats"].append(name)
        elif "【顶部当前群标题】" in line or "【顶部当前微信会话】" in line:
            parts = line.splitlines()
            in_wc_left = False
            for idx_p, ln_p in enumerate(parts):
                if ("顶部当前群标题" in ln_p or "顶部当前微信会话" in ln_p) and idx_p + 1 < len(parts):
                    info["qq_header"] = parts[idx_p + 1].strip()
                elif "【左侧会话列表】" in ln_p:
                    in_wc_left = True
                elif ln_p.startswith("【") and "左侧会话列表" not in ln_p:
                    in_wc_left = False
                elif in_wc_left and ln_p.strip():
                    cleaned_wc = re.sub(r"^[0Oo囗\s]+", "", ln_p.strip())
                    if len(cleaned_wc) >= 2 and not re.match(r"^(?:https?://|vless|vss|\[链接\])", cleaned_wc, re.I):
                        info["qq_chats"].append(cleaned_wc[:28])
        elif line.startswith("屏幕OCR文字:"):
            for seg in line.split(":", 1)[1].split(" | "):
                coord_m = re.search(r"@\((\d+),(\d+)\)", seg)
                name = seg.split("@(", 1)[0].strip()
                if name:
                    cx, cy = (int(coord_m.group(1)), int(coord_m.group(2))) if coord_m else (0, 0)
                    info["ocr"].append(name)
                    raw_ocr.append((name, cx, cy))
                    if coord_m:
                        info["ocr_coords"][name] = (cx, cy)

    is_chrome = info["fg_exe"] == "chrome.exe"
    # Exclude Chrome top chrome (tab strip y~20, address bar y~62, bookmarks bar y~100) from page-body matching!
    info["links_body"] = [nm for nm, _cx, cy in raw_links if not (is_chrome and 0 < cy < 135)]
    info["ocr_body"] = [nm for nm, _cx, cy in raw_ocr if not (is_chrome and 0 < cy < 135)]
    return info


_RUNNER_CONSOLE_EXES = frozenset({"powershell.exe", "pwsh.exe", "cmd.exe", "windowsterminal.exe"})
_CONSOLE_LOG_GARBAGE_RE = re.compile(r"(?:cstep\d+|\[step\s*\d+|exec=\d|obs=\d|ver=\d|未定位|艹=)", re.IGNORECASE)


def _is_clean_target_hit(until_kw: str, text: str, open_tabs: list[str] | None = None) -> bool:
    """Validate a scroll-until-target match so Chrome tab-bar OCR / garbled sidebar text never causes false done,
    while tolerating WinRT OCR space-dropping between CamelCase words (e.g. 'DeepSeekHarness', 'DeepSeekV4.1')."""
    t = str(text or "").strip()
    kw = str(until_kw or "").strip()
    if not t or not kw:
        return False
    if kw.isascii():
        # Match case-insensitively, rejecting lowercase-glued OCR typos like 'DeepSeeki*APl' or 'deepseekm.什么',
        # while ACCEPTING uppercase CamelCase / digit / CJK / space boundaries like 'DeepSeekHarness' & 'DeepSeekV4.1'.
        matched_span = False
        for m in re.finditer(re.escape(kw), t, re.IGNORECASE):
            prev_ch = t[m.start() - 1] if m.start() > 0 else ""
            next_ch = t[m.end()] if m.end() < len(t) else ""
            if prev_ch and prev_ch.isascii() and prev_ch.isalpha():
                continue
            if next_ch and next_ch.isascii() and next_ch.islower():
                continue
            matched_span = True
            break
        if not matched_span:
            return False
        if len(t) < max(len(kw) + 4, 10):
            return False
    else:
        if kw.casefold() not in t.casefold():
            return False
    # Reject heavily garbled OCR noise (e.g. "《《，．DeepSeek一")
    noise_punct = len(re.findall(r"[《》【】「」，。．·•*`~^|]", t))
    if noise_punct >= 3 and len(t) < 20:
        return False
    # Reject strings that merely echo an open Chrome tab title
    if open_tabs and len(t) <= 28:
        t_low = t.casefold()
        if any(t_low in tab.casefold() or tab.casefold() in t_low for tab in open_tabs if len(tab) >= 4):
            return False
    return True


def build_action_candidates(
    goal: str,
    ctx: dict[str, Any],
    *,
    current_substep: str = "",
    max_candidates: int = 10,
) -> tuple[str, dict[str, str], dict[str, dict[str, Any]]]:
    """Build compact scenario + grounded Chinese choices + action dict map for `chinese-decision-0.8b`.

    Returns: (scenario_text, criteria_map[id -> label], action_map[id -> AgentAction dict])
    Note: criteria_map always contains `"escalate"` so the local model can honestly defer to the big model.
    """
    fields = ctx.get("fields") or {}
    active_win = str(fields.get("active_window") or "")
    completed = list(fields.get("completed_steps") or [])
    obs_list = list(fields.get("opencv_observations") or [])
    last_result = str(fields.get("last_action_result") or "")
    lessons_summary = str(fields.get("lessons_summary") or "")
    avoid_sigs: set[str] = set(ctx.get("avoid_sigs") or ())
    focus_goal = current_substep.strip() or goal
    obs = _parse_obs_items(obs_list)
    goal_low = focus_goal.casefold()
    full_goal_low = goal.casefold()
    fg_exe = obs["fg_exe"]
    cur_url_low = obs["url"].casefold()
    # ALWAYS extract keyword from original user goal first so substep prose ("在搜索框中输入关键词") never pollutes it!
    kw = _extract_quoted_or_keyword(goal) or _extract_quoted_or_keyword(focus_goal)
    target_site = _target_site_for_goal(goal)
    chat_target = _extract_chat_target(goal) if any(k in full_goal_low for k in ("qq", "微信", "群", "消息", "文件传输助手")) else ""

    # Site & delivery precondition checks — prevents local 0.8B from searching on the wrong site or finishing prematurely!
    fg_title_low = (obs["fg_title"] or active_win).casefold()
    site_matched = target_site is None or (
        target_site[0] in cur_url_low
        or (not cur_url_low and any(a in fg_title_low for a in target_site[2]))
    )
    on_wrong_site = bool(fg_exe == "chrome.exe" and target_site is not None and not site_matched)
    needs_editor_delivery = any(w in full_goal_low for w in ("notepad++", "notepad", "记事本")) and any(
        w in full_goal_low for w in ("放到", "写入", "粘贴", "保存到", "新建")
    )
    # Only count type_text executed AFTER launching the editor (NOT search type_text in Chrome!)
    last_editor_launch = max(
        (i for i, c in enumerate(completed) if c.startswith(("launch(notepad++", "launch(notepad)"))),
        default=-1,
    )
    editor_written = fg_exe in ("notepad++.exe", "notepad.exe") and (
        (last_editor_launch >= 0 and any(c.startswith("type_text(") for c in completed[last_editor_launch + 1 :]))
        or (last_editor_launch < 0 and any(c.startswith("type_text(") and ("编辑" in c or "notepad" in c.casefold()) for c in completed))
    )
    in_editor_needing_synthesis = fg_exe in ("notepad++.exe", "notepad.exe") and needs_editor_delivery and not editor_written
    last_was_tool = any(
        completed and completed[-1].startswith(p)
        for p in ("system_info(", "office_tool(", "web_search(", "game_hud(", "find_text(", "code_act(", "call_code_agent(")
    )
    last_was_extract = bool(completed and completed[-1].startswith("extract_content("))

    criteria: dict[str, str] = {}
    actions: dict[str, dict[str, Any]] = {}
    seen_sigs: set[str] = set()

    def _add(aid: str, label: str, act: dict[str, Any]) -> None:
        if len(actions) >= max_candidates - 1:
            return
        try:
            action_sig = AgentAction(**act).signature()
            if action_sig in avoid_sigs:
                return
        except Exception:  # noqa: BLE001
            return
        sig = json.dumps(act, ensure_ascii=False, sort_keys=True)
        if sig in seen_sigs:
            return
        seen_sigs.add(sig)
        criteria[aid] = label
        actions[aid] = act

    # 0. Save As / File Save dialog handling (never spam Ctrl+S or click random desktop files inside Save As!)
    ocr_joined = " ".join(obs["ocr"])
    in_save_dialog = (
        any(k in fg_title_low for k in ("另存为", "save as", "保存为"))
        or (
            fg_exe in ("notepad++.exe", "notepad.exe")
            and any(k in ocr_joined for k in ("文件名", "保存类型", "隐藏文件夹"))
        )
    )
    if in_save_dialog:
        if any(k in ocr_joined for k in ("已存在", "此目标已包含", "是否替换", "确认另存为")):
            if any(k in full_goal_low for k in ("保存到", "保存为")):
                _add("save_confirm_replace", "目标文件已存在，按 Alt+Y 确认覆盖保存", {"action": "hotkey", "keys": "alt+y", "confidence": 0.94})
            else:
                _add("dialog_esc", "关闭重复文件/覆盖提醒对话框", {"action": "hotkey", "keys": "escape", "confidence": 0.9})
        else:
            m_fn = (
                re.search(r"(?:保存为|命名为|名为|为|叫)\s*[「“\"']?([A-Za-z0-9_\-.\u4e00-\u9fff]{1,40}\.(?:txt|md|docx|xlsx|csv|py|json|log))", goal, re.IGNORECASE)
                or re.search(r"([A-Za-z0-9_\-]+\.(?:txt|md|docx|xlsx|csv|py|json|log))", goal, re.IGNORECASE)
            )
            if m_fn:
                fname = m_fn.group(1).strip()
                save_path = str(Path.home() / "Desktop" / fname) if "桌面" in goal else fname
                _add(
                    "save_filename",
                    f"在另存为对话框的文件名框直接输入「{save_path}」并回车保存",
                    {"action": "type_text", "text": save_path, "into": "文件名输入框", "enter": True, "confidence": 0.95},
                )
            else:
                _add(
                    "save_dialog_confirm",
                    "当前处于另存为对话框，直接按 Alt+S 确认保存默认文件名",
                    {"action": "hotkey", "keys": "alt+s", "confidence": 0.93},
                )
        criteria["escalate"] = "当前处于文件保存对话框，若需复杂路径或覆盖确认请升级大模型"
        recent = " -> ".join(c[:42] for c in completed[-3:]) or "刚开始"
        scenario = f"总目标：{goal[:80]}\n当前窗口：{active_win[:50]}（文件保存对话框）\n已完成：{recent}\n上一步结果：{last_result[:120]}"
        return scenario, criteria, actions

    # 0a-pre. OSWorld-MCP Hybrid CodeAct Gate:
    #         For CLI/pytest, multi-mirror HTTP probing, Excel/CSV math, or local file ops, escalate immediately
    #         to cloud CodeAct generation (unless a code_act already ran, or we're already inside an active Save-As dialog!).
    prefer_code, code_reason = should_prefer_codeact(goal)
    has_codeact_ran = any(c.startswith(("code_act(", "call_code_agent(")) for c in completed)
    if prefer_code and not has_codeact_ran and not last_was_tool and not completed:
        criteria["escalate"] = f"{code_reason} → 升级大模型生成 code_act 一步精准执行"
        scenario = f"总目标：{goal[:80]}\n当前窗口：{active_win[:50] or '未知'}\n已完成：刚开始\n建议：{code_reason}"
        return scenario, criteria, actions

    # 0a. Wrong-App / Runner-Console / Desktop-Shell Recovery Gate:
    #     If foreground drifted to our runner console (powershell/cmd/WindowsTerminal) or desktop shell
    #     (Program Manager / empty explorer / 快速设置) during a GUI app task, NEVER offer OCR clicks
    #     (clicking PowerShell triggers QuickEdit and freezes stdout!) or blind hotkeys; ONLY offer launch!
    goal_apps = _detect_apps(goal)
    goal_wants_console = any(w in full_goal_low for w in ("powershell", "cmd", "命令行", "终端", "terminal"))
    in_runner_console = bool(fg_exe in _RUNNER_CONSOLE_EXES and not goal_wants_console)
    in_desktop_shell = bool(
        fg_exe == "explorer.exe"
        and fg_title_low in ("", "program manager", "快速设置")
        and "explorer" not in goal_apps
    )
    recovery_apps = list(goal_apps)
    if target_site is not None and "chrome" not in recovery_apps:
        recovery_apps.insert(0, "chrome")
    if (in_runner_console or in_desktop_shell) and not last_was_tool and recovery_apps:
        _launch_map = {
            "chrome": ("launch_chrome", "启动或切换到 Chrome 浏览器窗口", "chrome"),
            "qq": ("launch_qq", "启动或切换到 QQ 窗口", "qq"),
            "wechat": ("launch_wechat", "启动或切换到微信窗口", "wechat"),
            "notepad++": ("launch_npp", "启动或切换到 Notepad++ 编辑器", "notepad++"),
            "notepad": ("launch_notepad", "启动或切换到记事本", "notepad"),
            "code": ("launch_code", "打开或切换到 VS Code", "code"),
            "excel": ("launch_excel", "打开或切换到 Excel 表格", "excel"),
            "word": ("launch_word", "打开或切换到 Word 文档", "word"),
            "explorer": ("launch_explorer", "打开或切换到文件资源管理器", "explorer"),
            "settings": ("launch_settings", "打开 Windows 系统设置", "ms-settings:"),
        }
        for app_id in recovery_apps:
            if app_id in ("notepad++", "notepad") and needs_search_first and not any("extract_content(" in c for c in completed):
                continue
            spec = _launch_map.get(app_id)
            if spec is None:
                continue
            aid, lbl, app_arg = spec
            if app_id == "settings" and any(w in full_goal_low for w in ("wi-fi", "wifi", "wlan", "无线")):
                app_arg = "ms-settings:network-wifi"
            # Bypass avoid_sigs when trapped in console/desktop shell: focusing the target app is mandatory!
            act_dict = {"action": "launch", "app_name": app_arg, "confidence": 0.94}
            criteria[aid] = lbl
            actions[aid] = act_dict
        criteria["escalate"] = f"当前前台落在无关系统窗口（{fg_exe or active_win[:24]}），需切换回目标应用或升级大模型"
        recent = " -> ".join(c[:42] for c in completed[-3:]) or "刚开始"
        scenario = (
            f"总目标：{goal[:80]}\n"
            f"当前窗口：{fg_exe} ({active_win[:40]})【非目标应用，禁止点击控制台或桌面文字】\n"
            f"已完成：{recent}\n上一步结果：{last_result[:120]}"
        )
        return scenario, criteria, actions

    # 0b. When inside an editor (Notepad++) needing synthesized multi-line content (e.g. 10 titles or meeting minutes),
    #     do NOT feed random OCR clicks to 0.8B; escalate immediately to cloud so it types the exact text!
    if in_editor_needing_synthesis:
        criteria["escalate"] = "当前已在目标编辑器中，需由大模型整理并写入完整内容（禁止随机点 OCR）"
        recent = " -> ".join(c[:42] for c in completed[-3:]) or "刚开始"
        scenario = (
            f"总目标：{goal[:80]}\n当前窗口：{active_win[:50]}\n已完成：{recent}\n上一步结果：{last_result[:120]}"
        )
        return scenario, criteria, actions

    # 0c. Inside VS Code when tasked with running terminal commands (pytest/build/test),
    #     skip random code-editor OCR clicks and let cloud drive terminal/command cleanly.
    if fg_exe == "code.exe" and any(w in full_goal_low for w in ("pytest", "终端", "运行", "terminal")):
        criteria["escalate"] = "当前已在 VS Code，需由大模型在终端中精确执行命令并核验结果"
        recent = " -> ".join(c[:42] for c in completed[-3:]) or "刚开始"
        scenario = f"总目标：{goal[:80]}\n当前窗口：{active_win[:50]}\n已完成：{recent}\n上一步结果：{last_result[:120]}"
        return scenario, criteria, actions

    # 0d. Scroll-until-target stop condition (e.g. "一直往下翻，直到问题标题包含 DeepSeek 就停下")
    #     Prefer UIA visible_questions (zero OCR errors!), then scan PAGE BODY only (y >= 160 in Chrome)!
    m_until = re.search(r"直到.*?(?:包含|出现|找到)\s*[「“\"']?([A-Za-z0-9_.\-+\u4e00-\u9fff]{2,24})[」”\"']?", goal)
    if m_until and not on_wrong_site and (target_site is None or fg_exe == "chrome.exe"):
        until_kw = re.sub(r"(?:就停下|停止|为止)$", "", m_until.group(1)).strip()
        if until_kw:
            hit_line = next(
                (q for q in obs["questions"] if until_kw.casefold() in q.casefold()),
                "",
            )
            if not hit_line:
                body_pool = obs["links_body"] + obs["ocr_body"]
                for txt in body_pool:
                    coords = obs["link_coords"].get(txt) or obs["ocr_coords"].get(txt)
                    if fg_exe == "chrome.exe" and coords is not None and 0 < coords[1] < 160:
                        continue
                    if _is_clean_target_hit(until_kw, txt, obs["tabs"]):
                        hit_line = txt
                        break
            if hit_line:
                _add(
                    "done_found_target",
                    f"已在当前页面正文找到包含「{until_kw}」的条目「{hit_line[:32]}」，立即停下并完成",
                    {"action": "done", "result": f"已定位到包含「{until_kw}」的内容：{hit_line}", "confidence": 0.95},
                )
                criteria["escalate"] = "若需进一步核对页面上下文可升级大模型"
                recent = " -> ".join(c[:42] for c in completed[-3:]) or "刚开始"
                scenario = (
                    f"总目标：{goal[:80]}\n"
                    f"当前窗口：{active_win[:50]} | 已命中目标关键词「{until_kw}」\n"
                    f"已完成：{recent}\n上一步结果：{last_result[:120]}"
                )
                return scenario, criteria, actions

    # 0e. Video Fullscreen Gate: once Chrome has entered a video playback page (/video/) and goal asks for 全屏,
    #     immediately offer ONLY hotkey('f') so the 0ms gate fires before search boxes or sidebar links distract!
    #     Track per-navigation so opening a NEW /video/ after an earlier tab still triggers fullscreen cleanly.
    last_nav_i = max(
        (i for i, c in enumerate(completed) if c.startswith(("click_element(", "type_text("))),
        default=-1,
    )
    fs_ran_since_nav = any(c.startswith("hotkey(f)") for c in completed[last_nav_i + 1 :])
    if (
        "全屏" in full_goal_low
        and fg_exe == "chrome.exe"
        and "/video/" in cur_url_low
        and not fs_ran_since_nav
    ):
        _add("hotkey_fullscreen", "在视频播放页按 F 键切换全屏",
             {"action": "hotkey", "keys": "f", "confidence": 0.94})
        criteria["escalate"] = "若视频未聚焦或需点击全屏图标请升级大模型"
        recent = " -> ".join(c[:42] for c in completed[-3:]) or "刚开始"
        scenario = f"总目标：{goal[:80]}\n当前窗口：{active_win[:50]} | 已进入视频播放页，待全屏\n已完成：{recent}\n上一步结果：{last_result[:120]}"
        return scenario, criteria, actions

    # 0f. Settings Wi-Fi / Network Truth Gate: once Windows Settings > WLAN is visually open,
    #     query `system_info(network)` (netsh wlan) so we report the REAL connected SSID or exact
    #     disconnected status instead of dumping garbled OCR or mistaking adapter "WLAN 2" for a Wi-Fi name!
    in_settings = fg_exe == "applicationframehost.exe" or "设置" in fg_title_low
    wants_wifi_info = any(w in full_goal_low for w in ("wi-fi", "wifi", "wlan", "无线"))
    if in_settings and wants_wifi_info and not any(c.startswith("system_info(") for c in completed):
        _add(
            "sys_network_info",
            "设置页面已打开，调用系统网络接口读取真实的已连接 Wi-Fi 名称（避免把网卡名 WLAN 2 误作热点名）",
            {"action": "system_info", "query": "network", "confidence": 0.95},
        )
        criteria["escalate"] = "若需在设置页面进一步点击展开可用网络列表请升级大模型"
        recent = " -> ".join(c[:42] for c in completed[-3:]) or "刚开始"
        scenario = f"总目标：{goal[:80]}\n当前窗口：{active_win[:50]} | 设置已打开，待读取精确 Wi-Fi SSID\n已完成：{recent}\n上一步结果：{last_result[:120]}"
        return scenario, criteria, actions

    # 1. Done candidate — strictly gated so 0.8B NEVER declares premature done on wrong site / wrong QQ group / undelivered editor!
    remaining_substeps = int(ctx.get("remaining_substeps") or 0)
    needs_cloud_synthesis = any(w in full_goal_low for w in ("总结成", "整理出来", "要点", "对比", "归纳"))
    has_info_result = any(
        tag in last_result for tag in ("【", "sim_system_info", "sim_office_tool", "sim_web_search", "已获取")
    ) or (in_settings and not wants_wifi_info and last_was_extract and "OCR:" in last_result)
    _bad_code_out = (
        "无标准输出" in last_result
        or "DIR_NOT_FOUND" in last_result
        or "SRC_EXISTS: False" in last_result
        or "D_EXISTS: False" in last_result
        or "SRC_CANDIDATES: []" in last_result
        or "unrecognized arguments" in last_result
        or bool(re.search(r"(?m)^\s*(?:EXIT|EXITCODE)\s*=\s*[1-9]\d*\s*$", last_result))
        or bool(
            "【CodeAct(" in last_result
            and len(re.sub(r"（[^）]*）", "", last_result.split("\n", 1)[-1]).strip()) < 10
        )
    )
    needs_send_or_mutate = any(
        w in full_goal_low
        for w in ("发一条消息", "发条消息", "发消息", "发送", "回复", "移动到", "删掉", "删除", "填到", "保存为", "保存到")
    )
    needs_message_confirm = any(
        w in full_goal_low for w in ("发一条消息", "发条消息", "发消息", "发微信", "发给", "发送消息", "发邮件")
    ) and "把结果发给我" not in full_goal_low
    can_finish_with_info = (
        remaining_substeps == 0
        and not on_wrong_site
        and not (needs_editor_delivery and not editor_written)
        and not (needs_cloud_synthesis and last_was_extract)
        and not needs_message_confirm
        and not (needs_send_or_mutate and last_was_extract)
        and "failed" not in last_result
        and not _bad_code_out
        and has_info_result
    )
    if can_finish_with_info and last_was_extract:
        if (
            target_site is not None
            and not editor_written
            and target_site[0] not in cur_url_low
            and target_site[0] not in last_result.casefold()
        ):
            can_finish_with_info = False
        if chat_target:
            header_or_body = f"{obs['qq_header']} {last_result[:240]}"
            if fuzzy_text_score(chat_target, header_or_body) < 0.55:
                can_finish_with_info = False
    if can_finish_with_info and (last_was_tool or last_was_extract or "sim_" in last_result or "已获取" in last_result):
        raw_brief = re.sub(r"（(?:信息已获取|注意：内容已提取完成)[^）]*）", "", last_result.replace("passed:", "")).strip()
        # Never let a giant leading Baidu/search tracking URL consume the entire summary budget!
        brief_lines = [ln for ln in raw_brief.splitlines() if not re.match(r"^URL:\s*https?://\S{140,}$", ln.strip())]
        brief = ("\n".join(brief_lines).strip() or raw_brief)[:1800]
        _add("done_with_info", f"目标信息已核实齐全，直接完成任务并汇总结果（{brief[:36]}）",
             {"action": "done", "result": brief, "confidence": 0.9})

    # Detect whether search results have actually been extracted yet (prevents premature editor jumps!)
    needs_search_first = any(w in full_goal_low for w in ("搜索", "搜一下", "查找"))
    has_extracted_results = any("extract_content(" in c and "未找到" not in c for c in completed)
    substep_wants_editor = bool(current_substep.strip()) and any(
        w in current_substep.casefold() for w in ("notepad", "记事本", "写入", "粘贴", "放到", "保存")
    )

    # 2. App launching / focusing candidates for apps mentioned in focus_goal but not currently foreground
    for app_id in _detect_apps(focus_goal):
        if app_id == "game":
            continue
        if app_id in ("notepad++", "notepad") and (on_wrong_site or (needs_search_first and not has_extracted_results and not substep_wants_editor)):
            continue
        if app_id == "chrome" and fg_exe != "chrome.exe":
            _add("launch_chrome", "启动或切换到 Chrome 浏览器窗口", {"action": "launch", "app_name": "chrome", "confidence": 0.9})
        elif app_id == "qq" and fg_exe not in ("qq.exe", "qqnt.exe"):
            _add("launch_qq", "启动或切换到 QQ 窗口", {"action": "launch", "app_name": "qq", "confidence": 0.9})
        elif app_id == "wechat" and fg_exe not in ("wechat.exe", "weixin.exe"):
            _add("launch_wechat", "启动或切换到微信窗口", {"action": "launch", "app_name": "wechat", "confidence": 0.9})
        elif app_id == "notepad++" and fg_exe != "notepad++.exe":
            _add("launch_npp", "启动或切换到 Notepad++ 编辑器", {"action": "launch", "app_name": "notepad++", "confidence": 0.9})
        elif app_id == "notepad" and fg_exe != "notepad.exe":
            _add("launch_notepad", "启动或切换到记事本", {"action": "launch", "app_name": "notepad", "confidence": 0.9})
        elif app_id == "explorer" and fg_exe != "explorer.exe":
            _add("launch_explorer", "打开或切换到文件资源管理器", {"action": "launch", "app_name": "explorer", "confidence": 0.9})
        elif app_id == "excel" and fg_exe not in ("excel.exe", "et.exe"):
            _add("launch_excel", "打开或切换到 Excel 表格", {"action": "launch", "app_name": "excel", "confidence": 0.9})
        elif app_id == "code" and fg_exe != "code.exe":
            _add("launch_code", "打开或切换到 VS Code", {"action": "launch", "app_name": "code", "confidence": 0.9})
        elif app_id == "settings" and not in_settings:
            uri = "ms-settings:"
            if any(w in full_goal_low for w in ("wi-fi", "wifi", "wlan", "无线")):
                uri = "ms-settings:network-wifi"
            elif any(w in full_goal_low for w in ("网络", "internet", "以太网")):
                uri = "ms-settings:network"
            elif "蓝牙" in full_goal_low:
                uri = "ms-settings:bluetooth"
            elif any(w in full_goal_low for w in ("显示", "分辨率")):
                uri = "ms-settings:display"
            elif any(w in full_goal_low for w in ("声音", "音量")):
                uri = "ms-settings:sound"
            _add("launch_settings", f"直接打开 Windows 系统设置页面（{uri}）", {"action": "launch", "app_name": uri, "confidence": 0.92})

    # 3. Chrome tab matching — ONLY when Chrome is foreground AND we are not already on the target site!
    #    Also skip any tab that is already active (prevents clicking an already-active tab and failing with 100% sim).
    goal_terms = set(re.findall(r"[a-z0-9]{2,}|[\u4e00-\u9fff]{2}", full_goal_low))
    scored_tabs: list[tuple[float, int, str]] = []
    if fg_exe == "chrome.exe" and (target_site is None or on_wrong_site):
        tab_probes = list(target_site[2]) if target_site is not None else [
            t for t in goal_terms
            if t not in ("chrome", "浏览器", "标签", "网站", "网页", "搜索", "通过", "然后", "里面", "内容", "标题", "结果")
        ]
        for i, tab in enumerate(obs["tabs"]):
            if tab.casefold() in fg_title_low:
                continue
            best_s = max((fuzzy_text_score(probe, tab) for probe in tab_probes), default=0.0)
            if best_s >= 0.55:
                scored_tabs.append((best_s, i, tab))
        scored_tabs.sort(key=lambda x: x[0], reverse=True)
        for _, i, tab in scored_tabs[:3]:
            _add(f"tab_{i}", f"切换到 Chrome 标签页「{tab[:24]}」",
                 {"action": "click_element", "target": f"{tab} 标签页", "confidence": 0.9})

    # 3b. Site-Awareness Gate: Chrome is foreground on the WRONG website (e.g. NodeSeek when goal says Baidu!)
    #     WindowsDesktopDriver type_text(into="地址栏") already sends Ctrl+L automatically, so offer direct URL navigation in 1 step!
    if on_wrong_site and target_site is not None:
        domain, home_url, aliases = target_site
        nav_url = home_url
        nav_desc = f"直接在地址栏打开目标网址 {home_url} 并回车"
        # For Taobao search tasks (unless user explicitly demanded clicking homepage search bar),
        # jump directly to s.taobao.com/search?q=<kw> to bypass blocking homepage red-packet popups.
        # IMPORTANT: Do NOT rely on `&sort=sale-desc` alone (Taobao ignores it on initial load and
        # keeps 「综合」 selected!) — let the next 0ms gate click 「销量」 explicitly!
        explicit_site_search_box = bool(re.search(r"通过网站.{0,4}搜索功能", goal))
        if domain == "taobao.com" and kw and not explicit_site_search_box:
            nav_url = f"https://s.taobao.com/search?q={quote(kw)}"
            nav_desc = f"直接打开淘宝搜索结果页（关键词「{kw}」，跳过首页红包弹窗）"
        elif domain == "bilibili.com" and kw and not explicit_site_search_box:
            order_q = "&order=click" if any(w in full_goal_low for w in ("播放量", "最多播放")) else ""
            nav_url = f"https://search.bilibili.com/all?keyword={quote(kw)}{order_q}"
            nav_desc = f"直接打开 Bilibili 搜索结果页（关键词「{kw}」{'，按最多播放排序' if order_q else ''}）"
        _add("type_target_url", nav_desc,
             {"action": "type_text", "text": nav_url, "into": "地址栏", "enter": True, "confidence": 0.95})
        if not scored_tabs and domain == "nodeseek.com":
            # NodeSeek post tabs often don't have "NodeSeek" in their title; allow URL-based tab lookup once
            _add("find_site_tab", f"按网址查找已打开的 {aliases[0]} 标签页",
                 {"action": "click_element", "target": f"{aliases[0]} 标签页", "confidence": 0.88})
        criteria["escalate"] = f"当前网页({obs['url'][:40]})不是目标站点 {domain}，需升级大模型处理导航"
        recent = " -> ".join(c[:42] for c in completed[-3:]) or "刚开始"
        scenario = (
            f"总目标：{goal[:80]}\n"
            + (f"当前子步骤：{current_substep[:60]}\n" if current_substep else "")
            + f"当前窗口：{active_win[:50]} | 当前错误站点URL：{obs['url'][:70]}（目标站点：{domain}）\n"
            + f"已完成：{recent}\n上一步结果：{last_result[:120]}"
        )
        return scenario, criteria, actions

    # 4. QQ / WeChat left chat list — intersection-first fuzzy matching!
    #    If the current chat header ALREADY matches chat_target, do NOT click sidebar again; proceed to draft/confirm or extract!
    if fg_exe in ("qq.exe", "qqnt.exe", "wechat.exe", "weixin.exe"):
        already_in_chat = bool(chat_target and fuzzy_text_score(chat_target, obs["qq_header"]) >= 0.55)
        m_im_msg = re.search(r"(?:发一条消息|发条消息|发消息|发送|回复)\s*[：:]\s*([^\n]{1,120})", goal)
        if already_in_chat and m_im_msg:
            msg_body = m_im_msg.group(1).strip().strip("「」“”\"'")
            typed_msg = any(
                c.startswith("type_text(") and (msg_body[:10] in c or f"typed {len(msg_body)} chars" in c)
                for c in completed
            )
            if not typed_msg:
                _add(
                    "im_draft_message",
                    f"已在「{chat_target}」会话内，在底部输入框填入消息「{msg_body[:24]}」（不直接发送）",
                    {"action": "type_text", "text": msg_body, "into": "底部输入框", "enter": False, "confidence": 0.94},
                )
            else:
                _add(
                    "im_confirm_send",
                    f"消息「{msg_body[:24]}」已填入「{chat_target}」输入框，发送前请人工确认",
                    {"action": "ask_human", "question": f"已在「{chat_target}」输入框填入消息：「{msg_body}」，确认发送吗？", "confidence": 1.0},
                )
            criteria["escalate"] = "当前已在目标聊天会话内，若需调整回复内容请升级大模型"
            recent = " -> ".join(c[:42] for c in completed[-3:]) or "刚开始"
            scenario = f"总目标：{goal[:80]}\n当前窗口：{active_win[:50]} | 已进入会话「{chat_target}」\n已完成：{recent}\n上一步结果：{last_result[:120]}"
            return scenario, criteria, actions
        matched_chats: list[tuple[float, int, str]] = []
        if chat_target and not already_in_chat:
            for i, chat_name in enumerate(obs["qq_chats"]):
                sc = fuzzy_text_score(chat_target, chat_name)
                if sc >= 0.55:
                    matched_chats.append((sc, i, chat_name))
            matched_chats.sort(key=lambda x: x[0], reverse=True)
            for _, i, chat_name in matched_chats[:3]:
                _add(f"qq_{i}", f"点击匹配的群聊/好友「{chat_name[:22]}」（与「{chat_target}」交集匹配）",
                     {"action": "click_element", "target": chat_name, "confidence": 0.9})
            if not matched_chats:
                ctrl_f_just_ran = bool(completed and "hotkey(ctrl+f)" in completed[-1].casefold())
                search_item = next((c for c in obs["qq_chats"] if "搜索" in c), "")
                if ctrl_f_just_ran:
                    _add("qq_type_group", f"在 QQ 搜索框输入群名「{chat_target}」并回车搜索",
                         {"action": "type_text", "text": chat_target, "enter": True, "confidence": 0.9})
                elif search_item:
                    _add("qq_type_in_search", f"点击「{search_item}」并输入群名「{chat_target}」回车搜索",
                         {"action": "type_text", "text": chat_target, "into": search_item, "enter": True, "confidence": 0.9})
                else:
                    _add("qq_ctrl_f", f"当前左侧列表未见「{chat_target}」，按 Ctrl+F 打开搜索框查找",
                         {"action": "hotkey", "keys": "ctrl+f", "confidence": 0.9})
        elif not chat_target:
            for i, chat_name in enumerate(obs["qq_chats"][:4]):
                _add(f"qq_{i}", f"点击左侧群聊/好友「{chat_name[:20]}」",
                     {"action": "click_element", "target": chat_name, "confidence": 0.88})

    # 5a. Explicit Ctrl+F in-page find (e.g. "在当前打开的网页里按Ctrl+F查找API Key")
    wants_ctrl_f = any(w in full_goal_low for w in ("ctrl+f", "页内查找", "页面里查找", "网页里查找"))
    if wants_ctrl_f and kw and not any(c.startswith("find_text(") for c in completed):
        _add("find_in_page", f"按 Ctrl+F 在当前页面查找「{kw}」",
             {"action": "find_text", "query": kw, "scope": "page", "confidence": 0.92})

    # 5b. Webpage search / input box candidates when real keyword detected (ONLY on correct site & not already searched!)
    #     NEVER pick email / password / login / signup fields (e.g. GitHub "Enter your email") as a search box!
    _NON_SEARCH_INPUT_RE = re.compile(
        r"(?:email|e-mail|mail|邮箱|password|passwd|密码|phone|mobile|手机|username|account|账号|登录|login|sign\s*up|注册|comment|评论|回复)",
        re.IGNORECASE,
    )
    _SEARCH_INPUT_HINT_RE = re.compile(
        r"(?:搜索|查找|search|query|keyword|问|百度|知乎|帖子|商品|bilibili|b站|淘宝|京东|节点)",
        re.IGNORECASE,
    )
    already_searched_kw = bool(kw and cur_url_low and kw.casefold() in unquote(cur_url_low))
    if kw and obs["inputs"] and not on_wrong_site and not already_searched_kw and not wants_ctrl_f:
        valid_inputs = [
            nm for nm in obs["inputs"]
            if not _NON_SEARCH_INPUT_RE.search(nm)
            and (target_site is not None or _SEARCH_INPUT_HINT_RE.search(nm))
        ]
        if valid_inputs:
            picked_inp = valid_inputs[0]
            focused_valid = [nm for nm in obs["focused_inputs"] if nm in valid_inputs]
            if focused_valid:
                picked_inp = focused_valid[0]
            elif len(valid_inputs) >= 2:
                modal_inp = next(
                    (nm for nm in valid_inputs if obs["input_coords"].get(nm, (0, 0))[1] >= 200),
                    None,
                )
                if modal_inp:
                    picked_inp = modal_inp
            _add("type_input", f"在输入框「{picked_inp[:18]}」输入真实关键词「{kw}」并回车搜索",
                 {"action": "type_text", "text": kw, "into": picked_inp, "enter": True, "confidence": 0.9})
        elif fg_exe == "chrome.exe" and target_site is None and needs_search_first:
            # Sitting on an unrelated page with no search box (e.g. GitHub homepage email form or New Tab):
            # offer direct web_search or navigating to Baidu instead of clicking random OCR!
            _add("web_search_direct", f"直接联网搜索「{kw}」获取结果（无需在无关页面找框）",
                 {"action": "web_search", "query": kw, "scope": "web", "confidence": 0.9})
            _add("open_baidu", "在地址栏打开百度首页 https://www.baidu.com 进行搜索",
                 {"action": "type_text", "text": "https://www.baidu.com", "into": "地址栏", "enter": True, "confidence": 0.88})

    # 6. Top relevant foreground OCR / Link clickable items matching goal terms (fuzzy intersection)
    #    Skip screen-reader accessibility links, skip Settings breadcrumb after deep-URI open,
    #    skip clicking own site logo when already on target_site, and skip random clicks on search results!
    _click_junk = ("盲人用户", "读屏幕", "无障碍", "百度一下，你就知道", "使用百度前必读", "常用网站", "堂用网站", "用网站")
    _stop_terms = {
        "chrome", "浏览器", "标签", "网站", "网页", "站点", "然后", "里面", "内容", "标题", "结果",
        "通过", "打开", "点击", "备用", "主用", "镜像", "继续", "搜索", "教程", "安装", "问题",
        "一直", "往下", "直到", "包含", "停下",
    }
    if target_site is not None and site_matched:
        _stop_terms.update(a.casefold() for a in target_site[2])
    on_search_results_page = fg_exe == "chrome.exe" and any(
        tok in cur_url_low for tok in ("/search?", "/s?", "?q=", "&q=", "wd=")
    )
    just_opened_deep_settings = in_settings and any("launch(ms-settings:network" in c.casefold() for c in completed[-2:])
    wants_sales_sort = any(w in full_goal_low for w in ("按销量排序", "销量排序", "按销量"))
    # NEVER trust `sort=sale-desc` in URL alone — Taobao ignores it on initial navigation and leaves 「综合」 selected!
    # Require an actual passed click on 「销量」 in this episode!
    clicked_sales_sort = any("click_element(销量" in c and "failed" not in c.casefold() for c in completed)
    # 0ms deterministic gate #1: on Taobao search results page needing sales sort, click 「销量」 FIRST!
    if on_search_results_page and "taobao.com" in cur_url_low and wants_sales_sort and not clicked_sales_sort:
        _add(
            "click_sales_sort",
            "当前在淘宝搜索结果页但尚未真实点击「销量」排序按钮，立即点击「销量」切换排序",
            {"action": "click_element", "target": "销量", "confidence": 0.95},
        )
        criteria["escalate"] = "若页面未显示「销量」按钮或被弹窗遮挡请升级大模型"
        recent = " -> ".join(c[:42] for c in completed[-3:]) or "刚开始"
        scenario = f"总目标：{goal[:80]}\n当前窗口：{active_win[:50]} | 需真实点击「销量」排序\n已完成：{recent}\n上一步结果：{last_result[:120]}"
        return scenario, criteria, actions

    # 0ms deterministic gate #2: once 「销量」 has actually been clicked (or no sort needed), extract immediately —
    # NEVER let local 0.8B click into a random product detail tab!
    if (
        on_search_results_page
        and not has_extracted_results
        and not last_was_extract
        and "taobao.com" in cur_url_low
        and (clicked_sales_sort or not wants_sales_sort)
    ):
        _add(
            "extract_sorted_results",
            "已真实点击「销量」排序，立即提取前排商品名称和价格",
            {"action": "extract_content", "instruction": f"提取与「{focus_goal[:40]}」相关的前排商品列表与价格", "confidence": 0.95},
        )
        criteria["escalate"] = "若页面仍在加载或需翻页请升级大模型"
        recent = " -> ".join(c[:42] for c in completed[-3:]) or "刚开始"
        scenario = f"总目标：{goal[:80]}\n当前窗口：{active_win[:50]} | 已完成销量排序\n已完成：{recent}\n上一步结果：{last_result[:120]}"
        return scenario, criteria, actions

    goal_wants_result_click = (
        any(w in full_goal_low for w in ("打开播放", "点开", "进入", "播放量"))
        or (wants_sales_sort and not clicked_sales_sort)
    )
    if (
        not in_runner_console
        and not in_desktop_shell
        and not (on_search_results_page and not goal_wants_result_click)
        and not just_opened_deep_settings
    ):
        click_pool = (obs["links_body"] + obs["ocr_body"]) if fg_exe == "chrome.exe" else (obs["links"] + obs["ocr"])
        scored_clicks: list[tuple[float, str]] = []
        for txt in click_pool:
            if (
                len(txt) <= 1
                or len(txt) > 36
                or any(j in txt for j in _click_junk)
                or _CONSOLE_LOG_GARBAGE_RE.search(txt)
                or (kw and txt.count(kw[:2]) >= 2)
            ):
                continue
            best_c = 0.0
            for term in goal_terms:
                if term in _stop_terms:
                    continue
                best_c = max(best_c, fuzzy_text_score(term, txt))
            if best_c >= 0.65 or any(btn in txt for btn in ("关闭", "确定", "领取", "签到", "免费复活", "销量", "最多播放", "开始游戏")):
                scored_clicks.append((max(best_c, 0.6), txt))
        scored_clicks.sort(key=lambda x: x[0], reverse=True)
        for i, (_, txt) in enumerate(scored_clicks[:3]):
            _add(f"click_{i}", f"点击屏幕上可见元素「{txt[:22]}」",
                 {"action": "click_element", "target": txt, "confidence": 0.86})

    # 7. Standard safe information / navigation / save / game actions
    if (
        not last_was_extract
        and (
            any(k in goal_low for k in ("读取", "提取", "查看", "看看", "最新消息", "摘要", "总结", "金额", "内容", "账单", "返回", "前10", "标题"))
            or (on_search_results_page and not has_extracted_results)
        )
    ):
        # In QQ/WeChat, only offer extract if we're already in the matching group (or no specific group asked)
        qq_ready = (
            fg_exe not in ("qq.exe", "qqnt.exe", "wechat.exe", "weixin.exe")
            or not chat_target
            or fuzzy_text_score(chat_target, obs["qq_header"]) >= 0.55
        )
        if qq_ready and not on_wrong_site:
            _add("extract", "读取当前前台窗口或网页的完整文字内容",
                 {"action": "extract_content", "instruction": f"提取与「{focus_goal[:40]}」相关的关键信息", "confidence": 0.88})
    if any(k in goal_low for k in ("往下翻", "向下滚", "滚动", "翻页", "最新消息")):
        amt = 6 if any(k in full_goal_low for k in ("一直往下翻", "直到")) else 4
        _add("scroll_down", "向下滚动当前页面或聊天区域查看更多内容",
             {"action": "scroll", "direction": "down", "amount": amt, "confidence": 0.86})
    # If a CodeAct-preferred task already ran exploratory step 1 (e.g. locating xlsx files) and cannot
    # finish yet, escalate straight to cloud CodeAct step 2 instead of offering stray GUI hotkeys on Chrome!
    if prefer_code and has_codeact_ran and not can_finish_with_info:
        criteria["escalate"] = f"{code_reason} → 继续由大模型生成下一步 code_act 完成修改与核验"
        recent = " -> ".join(c[:42] for c in completed[-3:]) or "刚开始"
        scenario = f"总目标：{goal[:80]}\n当前窗口：{active_win[:50] or '未知'}\n已完成：{recent}\n上一步结果：{last_result[:160]}"
        return scenario, criteria, actions

    if (
        any(k in goal_low for k in ("保存", "存盘"))
        and fg_exe not in ("chrome.exe", "msedge.exe", "firefox.exe", "powershell.exe", "pwsh.exe", "cmd.exe", "windowsterminal.exe")
    ):
        _add("hotkey_save", "按 Ctrl+S 保存当前文档",
             {"action": "hotkey", "keys": "ctrl+s", "confidence": 0.9})
    if any(k in goal_low for k in ("弹窗", "关闭", "退回", "取消")):
        _add("hotkey_esc", "按 Esc 关闭当前弹窗或菜单",
             {"action": "hotkey", "keys": "escape", "confidence": 0.86})
    if any(k in goal_low for k in ("攻略", "搜一下", "搜索", "查一下")) and fg_exe != "chrome.exe" and not target_site:
        sc = "guide" if "攻略" in goal_low else "web"
        _add("web_search", f"直接联网搜索「{kw or focus_goal[:24]}」获取结果",
             {"action": "web_search", "query": kw or focus_goal[:40], "scope": sc, "confidence": 0.9})
    if any(k in goal_low for k in ("游戏", "打怪", "血量", "挂机", "boss", "副本")):
        _add("check_hud", "用 OpenCV 识别当前游戏画面状态与血蓝条",
             {"action": "game_hud", "scope": "hud", "confidence": 0.9})
    if any(k in goal_low for k in ("时间", "几点", "系统", "c盘", "内存", "wi-fi", "wifi", "进程")):
        _add("sys_overview", "直接调用本机系统信息工具查询精确数值",
             {"action": "system_info", "query": "overview", "confidence": 0.92})

    # Always include honest escalation escape hatch
    criteria["escalate"] = "以上候选中没有精确对应的操作，需要升级云端大模型规划或整理复杂文本"

    recent = " -> ".join(c[:42] for c in completed[-3:]) or "刚开始"
    lesson_line = ""
    if lessons_summary:
        first_fail = next((ln.strip() for ln in lessons_summary.splitlines() if "避坑" in ln or "踩坑" in ln or "⚠️" in ln), "")
        if first_fail:
            lesson_line = f"\n避坑提示：{first_fail[:90]}"
    scenario = (
        f"总目标：{goal[:80]}\n"
        + (f"当前子步骤：{current_substep[:60]}\n" if current_substep else "")
        + f"当前窗口：{active_win[:50] or '未知'}"
        + (f" | URL：{obs['url'][:70]}" if obs["url"] else "")
        + f"\n已完成：{recent}\n"
        + f"上一步结果：{last_result[:120]}"
        + lesson_line
    )
    return scenario, criteria, actions


# ---------------------------------------------------------------- Local Decision Adapter (chinese-decision-0.8b / Ollama)

def make_local_decider(
    endpoint: Any,
    *,
    min_confidence: float = 0.45,
    min_margin: float = 0.22,
    extra_sys_prompt: str = "",
) -> Callable[[dict[str, Any]], dict[str, Any]] | None:
    """Create a fast local step decider supporting BOTH `chinese_decision` (/v1/decide) AND local `ollama`."""
    if endpoint is None or not getattr(endpoint, "base_url", "") or not getattr(endpoint, "model", ""):
        return None
    provider = str(getattr(endpoint, "provider", "") or "")

    if provider == "chinese_decision":
        _ZERO_MS_GATE_IDS = frozenset({
            "save_filename",
            "save_confirm_replace",
            "save_dialog_confirm",
            "dialog_esc",
            "done_found_target",
            "im_draft_message",
            "im_confirm_send",
            "click_sales_sort",
            "extract_sorted_results",
            "hotkey_fullscreen",
            "sys_network_info",
        })

        def _decide_classifier(ctx: dict[str, Any]) -> dict[str, Any]:
            fields = ctx.get("fields") or {}
            goal = str(fields.get("goal") or "")
            substep = str(ctx.get("current_substep") or "")
            scenario, criteria, action_map = build_action_candidates(goal, ctx, current_substep=substep)
            # If only "escalate" exists (no grounded candidates), escalate immediately without HTTP call
            if len(criteria) <= 1:
                esc_why = str(criteria.get("escalate") or "无本地候选，需升级大模型")
                return {"action": "extract_content", "instruction": esc_why, "confidence": 0.2}
            # 0ms deterministic gate fast-path: zero-ambiguity recovery/completion gates
            # (console/desktop shell -> launch target app, Save-As filename dialog, scroll-until-target hit)
            # execute immediately without HTTP latency or accidental escalation to cloud!
            if len(action_map) == 1:
                sole_aid, sole_act = next(iter(action_map.items()))
                is_console_gate = "【非目标应用，禁止点击控制台或桌面文字】" in scenario and sole_aid.startswith("launch_")
                if sole_aid in _ZERO_MS_GATE_IDS or is_console_gate:
                    chosen = dict(sole_act)
                    chosen["confidence"] = round(max(0.92, float(chosen.get("confidence", 0.92))), 3)
                    chosen["_decision_source"] = f"gate:{sole_aid}"
                    log.info("确定性门控 0ms 直达: %s -> %s", sole_aid, chosen.get("action"))
                    return chosen
            try:
                t0 = time.perf_counter()
                pick = select_action(
                    endpoint,
                    scenario,
                    criteria,
                    question="为推进当前任务，下一步最应该执行哪一个候选操作？",
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                aid = pick["action"]
                conf = float(pick.get("confidence", 0.0))
                margin = float(pick.get("margin", 0.0))
                k = len(criteria)
                # Adaptive threshold: many candidates naturally have lower raw probability than 2 candidates
                eff_min_conf = min(min_confidence, max(0.30, 1.6 / max(2, k)))
                log.info(
                    "本地决策 %s (%.0fms): %s | p=%.2f margin=%.2f (k=%d)",
                    endpoint.model, elapsed_ms, aid, conf, margin, k,
                )
                if aid == "escalate" or aid not in action_map or conf < eff_min_conf or margin < min_margin:
                    # Return confidence < 0.5 so GuiAgentExecutor cleanly escalates to cloud big model
                    return {"action": "extract_content", "instruction": f"本地模型置信不足(p={conf:.2f},margin={margin:.2f})", "confidence": 0.25}
                chosen = dict(action_map[aid])
                # Map strong local decision into direct/strict band (>= 0.8 when confident, else >= 0.55)
                chosen["confidence"] = round(max(0.82 if (margin >= 0.45 and conf >= 0.55) else 0.68, min(0.96, conf)), 3)
                chosen["_decision_source"] = f"local:{endpoint.model}"
                return chosen
            except Exception as exc:  # noqa: BLE001
                log.warning("本地决策模型 %s 暂不可用（%s），自动升级大模型", endpoint.model, type(exc).__name__)
                return {"action": "extract_content", "instruction": f"本地模型不可用({type(exc).__name__})", "confidence": 0.1}

        return _decide_classifier

    # Local Ollama / OpenAI-compatible small chat model
    def _decide_local_chat(ctx: dict[str, Any]) -> dict[str, Any]:
        from .prompt import SYSTEM_PROMPT
        sys_msg = SYSTEM_PROMPT + (("\n" + extra_sys_prompt) if extra_sys_prompt else "") + (
            "\n输出要求：只返回一个包含 action 和 confidence 字段的合法 JSON 对象；"
            "不确定时把 confidence 设为 0.3，让系统升级大模型。"
        )
        try:
            raw = chat(endpoint, sys_msg, ctx["text"])
            parsed = extract_json(raw)
            if isinstance(parsed, dict) and "action" in parsed:
                parsed.setdefault("confidence", 0.75)
                parsed["_decision_source"] = f"local:{endpoint.model}"
                return parsed
        except Exception as exc:  # noqa: BLE001
            log.warning("本地小模型 %s 调用失败（%s），升级大模型", endpoint.model, type(exc).__name__)
        return {"action": "extract_content", "instruction": "本地模型输出异常，升级大模型", "confidence": 0.2}

    return _decide_local_chat


def make_async_local_decider(
    endpoint: Any,
    *,
    min_confidence: float = 0.45,
    min_margin: float = 0.22,
    extra_sys_prompt: str = "",
) -> Callable[[dict[str, Any]], Any] | None:
    """Async counterpart of `make_local_decider` backed directly by `aselect_action` / `achat`."""
    if endpoint is None or not getattr(endpoint, "base_url", "") or not getattr(endpoint, "model", ""):
        return None
    provider = str(getattr(endpoint, "provider", "") or "")

    if provider == "chinese_decision":
        _ZERO_MS_GATE_IDS = frozenset({
            "save_filename",
            "save_confirm_replace",
            "save_dialog_confirm",
            "dialog_esc",
            "done_found_target",
            "im_draft_message",
            "im_confirm_send",
            "click_sales_sort",
            "extract_sorted_results",
            "hotkey_fullscreen",
            "sys_network_info",
        })

        async def _adecide_classifier(ctx: dict[str, Any]) -> dict[str, Any]:
            fields = ctx.get("fields") or {}
            goal = str(fields.get("goal") or "")
            substep = str(ctx.get("current_substep") or "")
            scenario, criteria, action_map = build_action_candidates(goal, ctx, current_substep=substep)
            if len(criteria) <= 1:
                esc_why = str(criteria.get("escalate") or "无本地候选，需升级大模型")
                return {"action": "extract_content", "instruction": esc_why, "confidence": 0.2}
            if len(action_map) == 1:
                sole_aid, sole_act = next(iter(action_map.items()))
                is_console_gate = "【非目标应用，禁止点击控制台或桌面文字】" in scenario and sole_aid.startswith("launch_")
                if sole_aid in _ZERO_MS_GATE_IDS or is_console_gate:
                    chosen = dict(sole_act)
                    chosen["confidence"] = round(max(0.92, float(chosen.get("confidence", 0.92))), 3)
                    chosen["_decision_source"] = f"gate:{sole_aid}"
                    return chosen
            try:
                pick = await aselect_action(
                    endpoint,
                    scenario,
                    criteria,
                    question="为推进当前任务，下一步最应该执行哪一个候选操作？",
                )
                aid = pick["action"]
                conf = float(pick.get("confidence", 0.0))
                margin = float(pick.get("margin", 0.0))
                eff_min_conf = min(min_confidence, max(0.30, 1.6 / max(2, len(criteria))))
                if aid == "escalate" or aid not in action_map or conf < eff_min_conf or margin < min_margin:
                    return {"action": "extract_content", "instruction": f"本地模型置信不足(p={conf:.2f},margin={margin:.2f})", "confidence": 0.25}
                chosen = dict(action_map[aid])
                chosen["confidence"] = round(max(0.82 if (margin >= 0.45 and conf >= 0.55) else 0.68, min(0.96, conf)), 3)
                chosen["_decision_source"] = f"async_local:{endpoint.model}"
                return chosen
            except Exception as exc:  # noqa: BLE001
                log.warning("异步本地决策模型 %s 暂不可用（%s），自动升级大模型", endpoint.model, type(exc).__name__)
                return {"action": "extract_content", "instruction": f"本地模型不可用({type(exc).__name__})", "confidence": 0.1}

        return _adecide_classifier

    async def _adecide_local_chat(ctx: dict[str, Any]) -> dict[str, Any]:
        from .prompt import SYSTEM_PROMPT
        sys_msg = SYSTEM_PROMPT + (("\n" + extra_sys_prompt) if extra_sys_prompt else "") + (
            "\n输出要求：只返回一个包含 action 和 confidence 字段的合法 JSON 对象；"
            "不确定时把 confidence 设为 0.3，让系统升级大模型。"
        )
        try:
            raw = await achat(endpoint, sys_msg, ctx["text"])
            parsed = extract_json(raw)
            if isinstance(parsed, dict) and "action" in parsed:
                parsed.setdefault("confidence", 0.75)
                parsed["_decision_source"] = f"async_local:{endpoint.model}"
                return parsed
        except Exception as exc:  # noqa: BLE001
            log.warning("异步本地小模型 %s 调用失败（%s），升级大模型", endpoint.model, type(exc).__name__)
        return {"action": "extract_content", "instruction": "本地模型输出异常，升级大模型", "confidence": 0.2}

    return _adecide_local_chat


# ---------------------------------------------------------------- One-Shot Cloud Task Decomposer

_DECOMPOSE_SYSTEM = """你是任务拆解专家。用户给出了一个复杂的电脑操作任务，请把它拆解成 2~8 个细小、清晰、可按顺序执行的原子子步骤，交给程序与本地快速模型一步步执行。
只返回一个 JSON 对象，格式如下：
{
  "steps": [
    {"desc": "子步骤说明", "action": {"action": "launch", "app_name": "chrome", "confidence": 0.95}},
    {"desc": "需要在屏幕上识别后点击的子步骤（action 可为 null，由本地模型看屏幕选）", "action": null}
  ]
}
规则：
1. 能确定的无坐标基础动作（launch、hotkey、system_info、office_tool、game_hud、web_search、wait_until、scroll、key_hold、key_sequence、code_act、call_code_agent）直接给出合法 action JSON，程序可 0ms 零延迟直跑。
2. 遇到本地文件读写/移动、运行 pytest/命令行、多镜像站 HTTP 探测回退、Excel/CSV 精确计算时，优先生成 1 步 `call_code_agent`（多轮自调试核验）或简洁 `code_act` 动作，比多轮 GUI 点击快得多。
3. 强依赖当前屏幕动态文字的点击/输入步骤，把 action 设为 null 或给出清晰 target，写明 desc 交由本地模型看实时屏幕选出；涉及搜索时在 desc 里明确写出用户的真实搜索关键词。
4. 严禁输出任何像素坐标字段（x/y/cx/cy 等）；不要生成 done 步骤（最后由执行器核验后完成）。
5. 参考传入的历史成功经验与失败教训，主动避开已知无效路径。"""


def make_task_decomposer(
    planner_endpoint: Any,
) -> Callable[[str, dict[str, Any]], list[SubStep]] | None:
    """Create a one-shot complex-task decomposer backed by the cloud big model (e.g. DeepSeek)."""
    if (
        planner_endpoint is None
        or not getattr(planner_endpoint, "base_url", "")
        or not getattr(planner_endpoint, "model", "")
        or getattr(planner_endpoint, "provider", "") == "chinese_decision"
    ):
        return None

    def _decompose(goal: str, context_info: dict[str, Any]) -> list[SubStep]:
        payload = {
            "goal": goal,
            "active_window": context_info.get("active_window", ""),
            "matched_skills": context_info.get("matched_skills", [])[:2],
        }
        if context_info.get("prefer_codeact"):
            payload["prefer_codeact"] = str(context_info["prefer_codeact"])
        if context_info.get("draft_code_ref"):
            payload["draft_code_ref"] = str(context_info["draft_code_ref"])[:600]
        if context_info.get("lessons"):
            payload["lessons"] = str(context_info["lessons"])[:1000]
        try:
            raw = chat(planner_endpoint, _DECOMPOSE_SYSTEM, json.dumps(payload, ensure_ascii=False))
            obj = extract_json(raw)
            rows = obj.get("steps") if isinstance(obj, dict) else None
            if not isinstance(rows, list):
                return []
            out: list[SubStep] = []
            for item in rows[:10]:
                if not isinstance(item, dict):
                    continue
                desc = str(item.get("desc") or "").strip()
                act = item.get("action") if isinstance(item.get("action"), dict) else None
                if act is not None:
                    try:
                        act.setdefault("confidence", 0.9)
                        AgentAction(**act)  # validate strictly; reject bad coords/schema
                    except Exception:  # noqa: BLE001
                        act = None
                if desc or act is not None:
                    out.append(SubStep(desc=desc or str((act or {}).get("action", "")), action=act))
            return out
        except Exception as exc:  # noqa: BLE001
            log.warning("复杂任务拆解调用失败（%s），将退回逐步决策", type(exc).__name__)
            return []

    return _decompose
