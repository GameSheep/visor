"""对话中的桌面任务；支持时间、系统体检、上网搜、游戏攻略、邮件收发回复、消息、提醒与技能库浏览。"""
import logging
import re
import threading
import time

import yaml

from autogame import game_tools, office_tools
from autogame.desktop_posts import PostQueue, describe
from autogame.game_guides import save_guide
from autogame.gui_agent.skills import CATEGORY_LABELS, SkillLibrary
from autogame.paths import data
from autogame.system_tools import ReminderManager, current_time_report, system_status_report
from . import desktop_services as services

log = logging.getLogger(__name__)

_NUM = r"[0-9一二两三四五六七八九十]+"
_PREFIX = r"^(?:请|麻烦|帮我|请帮我|你帮我|我想|给我|快|先|现在)*\s*"
_NEG_PREFIX = re.compile(r"^(?:不想|不要|别|不用|不必|怎么|如何|为什么)")

_SEND = re.compile(
    _PREFIX + r"(?:给|向)\s*(.+?)\s*(?:发(?:一封|条|一条|个)?|发送)\s*(邮件|信息|消息|Telegram)\s*[，,:：、]?\s*(?:说[：:]?)?\s*(.+)$",
    re.I,
)
_REPLY_MAIL = re.compile(
    _PREFIX + rf"(?:回复|回)(?:一下)?(?:第\s*({_NUM})\s*封|这封|刚才那封)邮件\s*[，,:：、]?\s*(?:说[：:]?)?\s*(.+)$"
)
_READ = re.compile(
    _PREFIX + rf"(?:把|读|念|打开|查看|看|朗读)*第\s*({_NUM})\s*封(?:邮件)?(?:念给我听|读给我听|的内容|正文)?[。！!？?]?$"
)
_GUIDE = re.compile(
    _PREFIX + r"(?:找|查|搜|搜索|查查|搜搜|找找|搜一下|查一下|找一下)\s*(?:一下)?\s*(?:关于)?\s*(.+?攻略.*|攻略[：:\s]+.+)[。！!？?]?$"
)
_SAVE_GUIDE = re.compile(
    _PREFIX + r"(?:保存|记住|应用)(?:这条|刚才的|这份)?攻略(?:到\s*(.+?))?[。！!]?$"
)
_SEARCH = re.compile(
    _PREFIX + r"(?:上网|网上|联网)?(?:搜索|搜一下|搜一搜|查一下|查一查|搜搜)\s*(?:一下)?\s*[：:]?\s*(.+)"
)
_TIME = re.compile(
    _PREFIX + r"(?:看看|看下?|看一下|查查|查下?|查一下|告诉我|现在)?(?:现在)?(?:几点(?:了|钟)?|什么时间|当前时间|时间|今天几号|几号了|今天星期几|今天礼拜几|星期几|今天日期|看时间|查时间)[？?。！!]?$"
)
_CHECK = r"(?:查看|查查|查一下|查下|查|看看|看一下|看下|看|检查|体检)"
_SYSINFO_OVERVIEW = re.compile(
    _PREFIX + rf"{_CHECK}(?:一下)?(?:我的)?(?:电脑|本机)?(?:系统状态|系统信息|电脑状态|电脑配置|系统|性能)[？?。！!]?$"
)
_SYSINFO_DISK = re.compile(
    _PREFIX + rf"{_CHECK}(?:一下)?(?:我电脑的|电脑|本机)?(?:([A-Za-z])\s*盘|磁盘|硬盘|存储)(?:还剩多少|剩余|可用)?(?:空间|容量)?[？?。！!]?$"
)
_SYSINFO_MEM = re.compile(
    _PREFIX + rf"{_CHECK}(?:一下)?(?:电脑|本机)?内存(?:占用|使用率|情况|还剩多少)?[？?。！!]?$"
)
_SYSINFO_CPU = re.compile(
    _PREFIX + rf"{_CHECK}(?:一下)?(?:电脑|本机)?(?:cpu|处理器)(?:占用|负载|使用率|情况)?[？?。！!]?$",
    re.I,
)
_SYSINFO_NET = re.compile(
    _PREFIX + rf"{_CHECK}(?:一下)?(?:当前)?(?:连的什么|连接的)?(?:wi-?fi|无线网|网络状态|网络|本机\s*ip|ip地址)(?:名称|情况)?[？?。！!]?$",
    re.I,
)
_SYSINFO_BATTERY = re.compile(
    _PREFIX + rf"{_CHECK}(?:一下)?(?:电脑|本机)?(?:电量|电池|还有多少电)[？?。！!]?$"
)
_SYSINFO_PROCS = re.compile(
    _PREFIX + rf"{_CHECK}(?:一下)?(?:当前)?(?:运行了哪些|正在运行的|后台)?(?:进程|程序|谁占内存)[？?。！!]?$"
)
_REMIND = re.compile(
    _PREFIX + rf"({_NUM}(?:\.\d+)?|半)\s*个?\s*(小时|钟头|分钟|分|秒钟|秒)后\s*提醒我\s*[：:]?\s*(.+)[。！!]?$"
)
_LIST_REMINDERS = re.compile(
    _PREFIX + r"(?:查看|看看|列出|有哪些|查一下)?(?:我的)?提醒(?:列表|事项)?[？?。！!]?$"
)
_CANCEL_REMINDERS = re.compile(
    _PREFIX + r"(?:取消|清空|删除)(?:全部|所有)?提醒[。！!]?$"
)
_LIST_SKILLS = re.compile(
    _PREFIX + r"(?:你)?(?:有哪些|有什么|查看|列出|看看|展示)(?:全部|所有)?(?:技能|技能库|能力|本领)(?:列表)?[？?。！!]?$"
)
_VIEW_SKILL = re.compile(
    _PREFIX + r"(?:查看技能|技能详情|技能说明)\s*[：:]?\s*([A-Za-z0-9_-]+)[？?。！!]?$"
)
_READ_DOC = re.compile(
    _PREFIX + r"(?:读取|读一下|读|打开并读取|查看)(?:文档|文件|word|ppt|excel)\s*[：:]?\s*(.+)[。！!？?]?$",
    re.I,
)
_ANALYZE_TABLE = re.compile(
    _PREFIX + r"(?:分析|统计)(?:一下)?(?:表格|报表|excel|csv)\s*[：:]?\s*(.+?)(?:\s+(?:筛选|关键词)[：:]?\s*(.+))?[。！!？?]?$",
    re.I,
)
_FIND_FILES = re.compile(
    _PREFIX + r"(?:找|搜索|搜一下|查找)(?:本地)?文件\s*[：:]?\s*(.+)[。！!？?]?$"
)
_LIST_DIR_FILES = re.compile(
    _PREFIX + r"(?:看看|查看|列出|查一下)(桌面|文档|下载)(?:里|文件夹)?(?:有哪些|有什么)?文件[？?。！!]?$"
)
_ORGANIZE_PREVIEW = re.compile(
    _PREFIX + r"(?:整理|归类)(桌面|下载|文档)(?:预览|方案)?|预览整理\s*[：:]?\s*(.+)[。！!？?]?$"
)
_CALC = re.compile(
    _PREFIX + r"(?:算一下|帮我算|计算一下|计算)\s*[：:]?\s*([0-9(（+\-].+)[？?。！!]?$"
)
_OFFICE_REPORT = re.compile(
    _PREFIX + r"(?:写|生成)(?:一份)?(周报|工作周报|日报|工作日报|会议纪要)\s*[：:]\s*(.+)$",
    re.S,
)
_GAME_PRESETS = re.compile(
    _PREFIX + r"(?:游戏方案|游戏预设|查看游戏方案|支持哪些游戏(?:模式|方案|类型)?)[？?。！!]?$"
)
_DETECT_GAMES = re.compile(
    _PREFIX + r"(?:检测游戏|正在玩什么游戏|看看开了什么游戏|运行中的游戏)[？?。！!]?$"
)


def number(text):
    text = str(text).strip()
    if text == "半":
        return 0.5
    if text.isdecimal():
        return int(text)
    try:
        return float(text)
    except ValueError:
        pass
    digits = "零一二三四五六七八九"
    text = text.replace("两", "二")
    left, sep, right = text.partition("十")
    if sep:
        return (digits.index(left) if left else 1) * 10 + (digits.index(right) if right else 0)
    return digits.index(left)


def intent(text):
    t = text.strip()
    if not t:
        return None
    if t.rstrip("。！!") in ("采集进度", "查看采集进度", "取消采集", "停止采集", "确认发送", "取消发送", "桌面任务帮助"):
        return t.rstrip("。！!"), ()
    if _NEG_PREFIX.match(t):
        return None
    if m := _SEND.fullmatch(t):
        return "send", m.groups()
    if m := _REPLY_MAIL.fullmatch(t):
        return "reply_mail", m.groups()
    if m := _READ.fullmatch(t):
        return "read", m.groups()
    if re.fullmatch(
        _PREFIX + r"(?:看看|看下|看一下|看|读一下|查看|列出|打开|读|查查)(?:我的|我|今天|未读|最近|最新|重要|的|一下|有哪些|有啥|有什么|所有)*邮(?:件|箱)[。？?]?",
        t,
    ):
        return "mail", (("未读" in t), ("今天" in t), ("重要" in t))
    if m := _SAVE_GUIDE.fullmatch(t):
        return "save_guide", (m.group(1) or "",)
    if m := _GUIDE.fullmatch(t):
        raw_topic = m.group(1).strip(" ：:？?。！")
        raw_topic = re.sub(r"^攻略[：:\s]+", "", raw_topic).strip()
        if raw_topic:
            return "guide", (raw_topic,)
    if _TIME.fullmatch(t):
        return "time", ()
    if m := _SYSINFO_DISK.fullmatch(t):
        drive = m.group(1) or ""
        return "sysinfo", (f"{drive}盘" if drive else "disk",)
    if _SYSINFO_MEM.fullmatch(t):
        return "sysinfo", ("memory",)
    if _SYSINFO_CPU.fullmatch(t):
        return "sysinfo", ("cpu",)
    if _SYSINFO_NET.fullmatch(t):
        return "sysinfo", ("network",)
    if _SYSINFO_BATTERY.fullmatch(t):
        return "sysinfo", ("battery",)
    if _SYSINFO_PROCS.fullmatch(t):
        return "sysinfo", ("processes",)
    if _SYSINFO_OVERVIEW.fullmatch(t):
        return "sysinfo", ("overview",)
    if m := _REMIND.fullmatch(t):
        return "remind", m.groups()
    if _LIST_REMINDERS.fullmatch(t):
        return "reminders", ()
    if _CANCEL_REMINDERS.fullmatch(t):
        return "cancel_reminders", ()
    if m := _VIEW_SKILL.fullmatch(t):
        return "skill_detail", (m.group(1),)
    if _LIST_SKILLS.fullmatch(t):
        return "skills", ()
    if m := _OFFICE_REPORT.fullmatch(t):
        kind_cn, body = m.groups()
        rk = "meeting" if "会议" in kind_cn else ("daily" if "日报" in kind_cn else "weekly")
        return "office_report", (rk, body.strip())
    if m := _ANALYZE_TABLE.fullmatch(t):
        return "analyze_table", (m.group(1).strip(), (m.group(2) or "").strip())
    if m := _READ_DOC.fullmatch(t):
        return "read_doc", (m.group(1).strip(),)
    if m := _FIND_FILES.fullmatch(t):
        return "find_files", (m.group(1).strip(), "")
    if m := _LIST_DIR_FILES.fullmatch(t):
        return "find_files", ("", m.group(1).strip())
    if m := _ORGANIZE_PREVIEW.fullmatch(t):
        return "organize_preview", ((m.group(1) or m.group(2) or "桌面").strip(),)
    if m := _CALC.fullmatch(t):
        return "calc", (m.group(1).strip(),)
    if _GAME_PRESETS.fullmatch(t):
        return "game_presets", ()
    if _DETECT_GAMES.fullmatch(t):
        return "detect_games", ()
    if m := _SEARCH.fullmatch(t):
        return "search", m.groups()
    if t.startswith(("桌面任务：", "桌面任务:")) and t[5:].strip():
        return "goal", (t[5:].strip(),)
    return None


def _delay_seconds(num_text: str, unit: str) -> float:
    val = float(number(num_text))
    if unit in ("小时", "钟头"):
        return val * 3600.0
    if unit in ("分钟", "分"):
        return val * 60.0
    return val


class DesktopAssistant:
    def __init__(self, queue=None, *, skill_lib: SkillLibrary | None = None, reminders: ReminderManager | None = None):
        self.queue = queue or PostQueue()
        self._skill_lib = skill_lib
        self._reminders = reminders
        self.sessions = {}
        self.lock = threading.Lock()

    def _skills(self) -> SkillLibrary:
        if self._skill_lib is not None:
            return self._skill_lib
        lib = SkillLibrary(data("skills"), seed_defaults=True)
        lib.ensure_builtin_skills()
        return lib

    def _reminder_mgr(self) -> ReminderManager:
        if self._reminders is not None:
            return self._reminders
        return ReminderManager(data("logs", "desktop", "reminders.json"))

    def handle(self, action, sid):
        if not action:
            return {"ok": False, "source": "local", "reply": "未识别到桌面任务指令。", "error": "未识别到桌面任务指令。"}
        try:
            if action[0] in ("goal", "followup"):
                goal = action[1][0]
                ident = self.queue.prepare_goal(goal, followup=action[1][1] if action[0] == "followup" else None)
                reply = f"已排队：{goal}\n助手会先观察和规划，按 F9 可停止。"
                from autogame.desktop_build import stale_note
                note = stale_note(directory=self.queue.directory.parent)
                return {"ok": True, "source": "local", "desktop_job": ident,
                        "reply": reply + ("\n" + note if note else "")}
            reply = self.execute(action, sid)
        except ValueError as exc:
            return {"ok": False, "source": "local", "reply": str(exc), "error": str(exc)}
        except Exception as exc:
            # 服务异常可能附带登录名、令牌或完整请求 URL。
            log.warning("桌面任务 %s 未完成 (%s)", action[0], type(exc).__name__)
            reply = "任务未确认完成（" + type(exc).__name__ + "）。请检查网络和 desktop.local.yaml 中对应服务的配置。"
            return {"ok": False, "source": "local", "reply": reply, "error": reply}
        return {"ok": True, "source": "local", "reply": reply}

    def execute(self, action, sid):
        kind, args = action
        if kind == "桌面任务帮助":
            return (
                "支持的能力：\n"
                "• 深度办公：读取文档 <路径>（Word/Excel/PPT/CSV）、分析表格 <路径>、找文件 <关键词>、整理桌面预览、算一下 (120+80)*0.85、写周报：<要点>、写会议纪要：<要点>\n"
                "• 游戏能力：游戏方案、检测游戏、找一下<游戏名>攻略、保存攻略到<游戏名>、F8 自动玩游戏与 F9 急停\n"
                "• 看时间/设提醒：现在几点了、10分钟后提醒我开会、查看提醒\n"
                "• 查系统状态：查系统、查一下C盘空间、看看CPU/内存、看看连的什么Wi-Fi、查进程\n"
                "• 邮件与消息：看看今天的未读邮件、读第二封、回复第二封邮件说收到、给小王发消息说晚十分钟到\n"
                "• 技能与桌面操作：你有哪些技能、查看技能 <名>、桌面任务：<任意电脑操作目标>、采集进度"
            )
        if kind == "read_doc":
            return office_tools.read_document(args[0])
        if kind == "analyze_table":
            return office_tools.analyze_table(args[0], keyword=args[1] if len(args) > 1 else "")
        if kind == "find_files":
            kw, folder = args[0], (args[1] if len(args) > 1 else "")
            rows = office_tools.find_files(kw, directory=folder)
            if not rows:
                return f"未找到匹配的文件（关键词：{kw or '全部'}，目录：{folder or '桌面/文档/下载'}）。"
            lines = [f"【找到 {len(rows)} 个文件】"]
            for i, r in enumerate(rows[:15], 1):
                lines.append(f"{i}. {r['name']}（{r['modified']}）— {r['path']}")
            return "\n".join(lines)
        if kind == "organize_preview":
            return office_tools.organize_folder_preview(args[0])
        if kind == "calc":
            return office_tools.safe_eval_math(args[0])
        if kind == "office_report":
            rk, body = args
            res = office_tools.create_office_report(rk, body)
            return f"已生成「{res['title']}」\nWord 文档：{res['docx_path']}\nMarkdown：{res['md_path']}"
        if kind == "game_presets":
            return game_tools.format_game_presets_report()
        if kind == "detect_games":
            try:
                from autogame.desktop_collector import _find_window
                from autogame.executor.windows_local import Desktop
                wins = _find_window(Desktop(), lambda _h, exe, title: bool(title.strip()))
            except Exception:  # noqa: BLE001
                wins = []
            games = game_tools.detect_running_games(wins)
            if not games:
                return "当前未检测到已知游戏窗口在运行。说“游戏方案”可查看支持的 9 套跨品类操作方案。"
            lines = ["【检测到运行中的游戏/平台】"]
            for i, g in enumerate(games, 1):
                gd = "已有玩法攻略" if g["has_guide"] else "暂无攻略（可说“找一下XX攻略”）"
                lines.append(f"{i}. {g['game']}（{g['exe']}｜推荐预设 {g['recommended_preset']}｜{gd}）")
            return "\n".join(lines)
        if kind == "time":
            return current_time_report()
        if kind == "sysinfo":
            return system_status_report(args[0] if args else "overview")
        if kind == "skills":
            lib = self._skills()
            cards = lib.load_all(include_drafts=False)
            grouped: dict[str, list[str]] = {}
            for c in cards:
                label = CATEGORY_LABELS.get(c.category, c.category)
                grouped.setdefault(label, []).append(f"  - {c.name}：{c.description}")
            lines = [f"当前已内置并激活 {len(cards)} 项技能（说“查看技能 <名称>”看完整步骤）："]
            for cat, rows in grouped.items():
                lines.append(f"\n【{cat}】({len(rows)})")
                lines.extend(rows)
            return "\n".join(lines)
        if kind == "skill_detail":
            return self._skills().skill_view(args[0])
        if kind == "remind":
            num_text, unit, content = args
            item = self._reminder_mgr().add(content, _delay_seconds(num_text, unit))
            return f"已设好提醒：{item['due_label']} 提醒你「{item['text']}」（编号 {item['id']}）。"
        if kind == "reminders":
            items = self._reminder_mgr().list_items()
            if not items:
                return "当前没有待触发的提醒。"
            lines = ["【当前提醒列表】"]
            for i, it in enumerate(items, 1):
                tag = "（已到点！）" if it["is_due"] else f"（还剩 {max(0, int(it['remaining_s']))} 秒）"
                lines.append(f"{i}. {it['due_label']} — {it['text']} {tag}")
            return "\n".join(lines)
        if kind == "cancel_reminders":
            n = self._reminder_mgr().cancel_all()
            return f"已取消全部 {n} 条提醒。" if n else "当前没有需要取消的提醒。"
        if kind == "posts":
            count = number(args[0])
            mode = args[1] if len(args) > 1 else "full"
            self.queue.prepare(count, mode=mode, auto_start=True)
            what = "条标题" if mode == "titles" else "篇正文"
            return f"已收到，正在自动切到浏览器采集 {count} {what}（按 F9 可随时急停）。"
        if kind in ("取消采集", "停止采集"):
            self.queue.cancel()
            return describe(self.queue.snapshot())
        if kind in ("采集进度", "查看采集进度"):
            return describe(self.queue.snapshot())
        if kind == "search":
            return services.search_web(args[0])

        now = time.monotonic()
        with self.lock:
            self.sessions = {k: v for k, v in self.sessions.items() if now - v["at"] < 1800}
            state = self.sessions.setdefault(sid, {"mail": [], "last_mail_ref": None, "draft": None, "last_guide": None})
            state["at"] = now
            gate = state.setdefault("lock", threading.Lock())

        if kind == "guide":
            topic = args[0]
            result = services.search_game_guide(topic)
            with gate:
                state["last_guide"] = (topic, result)
            return result

        if kind == "save_guide":
            with gate:
                last_guide = state.get("last_guide")
            if not last_guide:
                return "当前会话还没有查过攻略，请先说“找一下<游戏名>攻略”。"
            topic, text = last_guide
            game_name = (args[0] or re.sub(r"攻略.*$", "", topic).strip() or topic)[:100]
            save_guide(game_name, text[:2900])
            try:
                from autogame.human_teaching import HumanKnowledgeHub

                HumanKnowledgeHub().sync_game_guide(game_name, text[:2900])
            except Exception:  # noqa: BLE001
                pass
            return f"已将攻略保存到游戏玩法说明「{game_name}」并同步至三层记忆库，下次执行或按 F8 时立即生效。"

        path = data("desktop.local.yaml")
        cfg = (yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}) if path.exists() else {}
        with gate:
            if kind == "mail":
                state["mail"] = []
                state["last_mail_ref"] = None
                rows = services.mail(cfg, unread=args[0], today=args[1], important=args[2])
                state["mail"] = [ref for ref, _ in rows]
                return "\n".join(f"{i}. {desc}" for i, (_, desc) in enumerate(rows, 1)) or "没有找到符合条件的邮件。"
            if kind == "read":
                n = int(number(args[0]))
                if not 1 <= n <= len(state["mail"]):
                    return "当前列表没有这封邮件，请先说“看看邮件”。"
                ref = state["mail"][n - 1]
                state["last_mail_ref"] = ref
                return services.mail(cfg, ref=ref)
            if kind == "reply_mail":
                num_raw, body = args
                if num_raw:
                    n = int(number(num_raw))
                    if not 1 <= n <= len(state["mail"]):
                        return "当前列表没有这封邮件，请先说“看看邮件”。"
                    ref = state["mail"][n - 1]
                else:
                    ref = state.get("last_mail_ref") or (state["mail"][0] if state["mail"] else None)
                    if not ref:
                        return "当前没有可回复的邮件，请先说“看看邮件”或“读第一封”。"
                target, subject = services.mail_reply_info(cfg, ref)
                state["draft"] = ("email", target, body, subject)
                return f"待回复邮件给 {target}（主题：{subject}）\n{body}\n说“确认发送”或“取消发送”。"
            if kind == "send":
                person, label, body = args
                channel = "email" if label == "邮件" else "telegram"
                state["draft"] = None
                target = services.destination(cfg, person, channel)
                state["draft"] = (channel, target, body)
                return f"待发 {channel} 给 {person}（{target}）\n{body}\n说“确认发送”或“取消发送”。"
            if kind not in ("确认发送", "取消发送"):
                raise ValueError("未知桌面任务")
            draft = state["draft"]
            state["draft"] = None
            if not draft:
                return "当前没有待发送的消息。"
            if kind == "取消发送":
                return "已取消发送。"
            try:
                if len(draft) == 4:
                    services.deliver(cfg, draft[0], draft[1], draft[2], subject=draft[3])
                else:
                    services.deliver(cfg, *draft)
            except (ValueError, services.smtplib.SMTPRecipientsRefused, services.smtplib.SMTPResponseException):
                state["draft"] = draft
                raise ValueError("服务未接受消息，草稿已保留，可更正配置后确认发送")
            except Exception as exc:
                raise ValueError("投递结果未知，请先核对收件记录再决定是否重发") from exc
            return "发送服务已接受给 " + draft[1] + " 的消息。"
