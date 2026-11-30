"""跨对话服务与 F8 纯键鼠采集器的单机任务队列。"""
import contextlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import time
import uuid

from autogame.paths import data

#: 模型有时会把自己加的编号一起塞进标题，文件里又统一编号，于是成了"1. 1. xxx"。
#: 只认"1. "（点后必须有空格）这种形状 —— 否则 "3.99 的套餐" 会被削成 "99 的套餐"。
_NUMBERING = re.compile(r"^\s*(?:[#＃]?\d{1,3}[、,，]\s*|[#＃]?\d{1,3}[.)．]\s+|[-*•]\s+)")


def _norm(text) -> str:
    return re.sub(r"\s+", "", str(text or "")).casefold()


def _same_text(left, right) -> bool:
    """标题和"正文"是不是同一句话（空格、全半角差异不算）。"""
    a, b = _norm(left), _norm(right)
    return bool(a) and a == b


def _clean_title(text: str) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    stripped = _NUMBERING.sub("", text).strip()
    return stripped if len(stripped) >= 2 else text


def _clean_body(text: str, title: str) -> str:
    """正文去重：只有标题、或者第一行就是标题时，不要重复写两遍。"""
    lines = [line.strip() for line in str(text or "").replace("\r\n", "\n").split("\n")]
    while lines and not lines[0]:
        lines.pop(0)
    if lines:
        # 模型常把列表编号一起带进正文（"1. 标题"），和清理后的标题对不上，
        # 于是同一句话写了两遍。第一行也按标题的规则清一次再比。
        lines[0] = _clean_title(lines[0])
    if lines and _same_text(lines[0], title):
        lines.pop(0)
    body = "\n".join(line for line in lines if line).strip()
    return "" if _same_text(body, title) else body


class PostQueue:
    def __init__(self, directory=None):
        self.directory = Path(directory) if directory else data("logs", "desktop")

    @contextlib.contextmanager
    def transaction(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        with contextlib.closing(sqlite3.connect(self.directory / "tasks.db", timeout=3)) as db:
            with db:
                db.execute("CREATE TABLE IF NOT EXISTS current (id INTEGER PRIMARY KEY, value TEXT)")
                db.execute("CREATE TABLE IF NOT EXISTS history (id TEXT PRIMARY KEY, value TEXT)")
                db.execute("BEGIN IMMEDIATE")
                row = db.execute("SELECT value FROM current WHERE id=1").fetchone()
                job = json.loads(row[0]) if row else {}
                before = job.copy()
                before["posts"] = list(job.get("posts", []))
                yield job
                if job and job != before:
                    if row and before.get("id") != job.get("id"):
                        db.execute("INSERT OR REPLACE INTO history VALUES (?, ?)", (before["id"], row[0]))
                    db.execute("INSERT OR REPLACE INTO current VALUES (1, ?)",
                               (json.dumps(job, ensure_ascii=False),))

    def prepare(self, count, *, mode="full", auto_start=True):
        if not 1 <= count <= 50:
            raise ValueError("每次可采集 1 到 50 篇")
        with self.transaction() as job:
            if job.get("state") in ("running", "pending"):
                raise ValueError("已有采集任务，请先查看采集进度或取消采集")
            job.clear()
            job.update(id=uuid.uuid4().hex, state="pending", kind="posts", mode=mode, auto_start=auto_start,
                       count=count, posts=[], note="等待自动启动" if auto_start else "等待 F8")

    def prepare_goal(self, goal: str, *, count: int = 0, followup=None):
        goal = str(goal or "").strip()
        if not goal:
            raise ValueError("请说明要执行的目标")
        with self.transaction() as job:
            if followup:
                if job.get("id") != followup or job.get("state") != "clarify":
                    raise ValueError("上一条问题已结束，请重新说明目标")
                goal = f"先前目标：{job['goal']}\n待澄清：{job['note']}\n用户最新回答或新要求：{goal}"
            if job.get("state") in ("running", "pending"):
                raise ValueError("已有桌面任务正在进行，请先查看采集进度或取消采集")
            job.clear()
            job.update(id=uuid.uuid4().hex, state="pending", kind="goal", mode="titles", auto_start=True,
                       goal=goal, count=count, posts=[], note="等待智能体启动")
            return job["id"]

    def start(self, title):
        with self.transaction() as job:
            if job.get("state") != "pending":
                return None
            note = "正在观察桌面并拟定验收条件" if job.get("kind") == "goal" else "纯键鼠采集中"
            job.update(state="running", title=title, updated=time.time(), note=note)
            return job["id"]

    def recover_interrupted(self):
        with self.transaction() as job:
            if job.get("state") == "running":
                from .desktop_agent import _zhihu_scroll_keyword
                if job.get("kind") == "goal" and _zhihu_scroll_keyword(job.get("goal", "")):
                    job.update(state="pending", note="执行器已恢复，重新观察知乎页面")
                else:
                    job.update(state="stopped", note="执行器中断，保留最后检查点：" + job.get("note", ""))

    def snapshot(self, ident=None):
        path = self.directory / "tasks.db"
        if not path.exists():
            return {}
        with contextlib.closing(sqlite3.connect(path, timeout=3)) as db:
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            row = db.execute("SELECT value FROM current WHERE id=1").fetchone() if "current" in tables else None
            job = json.loads(row[0]) if row else {}
            if ident is None or job.get("id") == ident:
                return job
            row = db.execute("SELECT value FROM history WHERE id=?", (ident,)).fetchone() if "history" in tables else None
            return json.loads(row[0]) if row else {}

    def cancel(self, note="用户已停止"):
        with self.transaction() as job:
            if job.get("state") in ("pending", "running", "clarify"):
                job.update(state="stopped", note=note)
                return True
        return False

    def add_post(self, ident, *, title, body="", url=""):
        raw_body = str(body or "").strip()
        title = _clean_title(str(title or ""))
        body = _clean_body(raw_body, title)
        url = str(url or "").strip()
        if not title:
            raise ValueError("帖子标题为空")
        with self.transaction() as job:
            if job.get("state") != "running" or job.get("id") != ident:
                return {"stop": True, "done": False, "path": job.get("path", "")}
            # 只要求"调用方给了正文"；正文和标题相同会被去重，不算没给。
            if job.get("mode", "full") != "titles" and not raw_body:
                raise ValueError("帖子正文为空")
            key = url or title
            seen = {(p.get("url") or p.get("title")) for p in job["posts"]}
            if key not in seen:
                job["posts"].append({"url": url, "title": title, "body": body})
                prefix = "Desktop" if job.get("kind") == "goal" else "NodeSeek"
                path = self.directory / f"{prefix}-{job['id']}.txt"
                blocks = []
                for n, p in enumerate(job["posts"], 1):
                    header = f"{n}. {p['title']}"
                    if p.get("url") and not (job.get("kind") == "goal" and job.get("mode") == "titles"):
                        header += f"\n{p['url']}"
                    # 正文若和标题相同，只留标题 —— 两行一样的话，用户会以为采错了。
                    text = "" if _same_text(p.get("body"), p["title"]) else str(p.get("body") or "")
                    blocks.append(f"{header}\n\n{text}" if text else header)
                sep = "\n" if job.get("mode") == "titles" else "\n\n"
                tmp = path.with_suffix(".tmp")
                tmp.write_text(sep.join(blocks) + "\n", encoding="utf-8-sig")
                os.replace(tmp, path)
                job["path"] = str(path)
            job["updated"] = time.time()
            done = bool(job.get("count")) and len(job["posts"]) >= job["count"]
            if done and job.get("kind") != "goal":
                job.update(state="done", note="已保存")
            return {"stop": done, "done": done, "path": job.get("path", "")}

    def finish(self, ident, note, *, state="stopped"):
        with self.transaction() as job:
            if job.get("id") == ident and (job.get("state") == "running" or job.get("state") == state == "done"):
                job["state"] = state
                job["note"] = note
                job["updated"] = time.time()

    def progress(self, ident, note):
        with self.transaction() as job:
            if job.get("id") == ident and job.get("state") == "running":
                job.update(note=note, checkpoint=note, updated=time.time())


def open_editor(path):
    candidates = [
        shutil.which("notepad++"),
        *(str(Path(os.environ.get(k, "")) / "Notepad++" / "notepad++.exe")
          for k in ("ProgramFiles", "ProgramFiles(x86)")),
    ]
    exe = next((p for p in candidates if p and Path(p).is_absolute() and Path(p).is_file()), None)
    if not exe:
        raise FileNotFoundError("已保存，未找到 Notepad++")
    subprocess.Popen([exe, path])


def describe(job):
    if not job:
        return "还没有桌面任务。"
    if job.get("kind") == "goal":
        count = len(job["posts"])
        suffix = f"；已保存 {count} 条" if count else ""
        return str(job["note"]) + suffix + ("　文件：" + job["path"] if job.get("path") else "")
    total = f"/{job['count']}" if job.get("count") else ""
    return f"{job['note']}，已采集 {len(job['posts'])}{total} 篇。" + (" 文件：" + job["path"] if job.get("path") else "")
