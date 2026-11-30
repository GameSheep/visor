"""将模型给出的验收条件限制在执行器可以独立观测的范围内。"""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Completion:
    window: str = ""
    visible: tuple[str, ...] = ()
    count: int = 0
    editor: str = ""
    body: bool = False

    @classmethod
    def parse(cls, value):
        if not isinstance(value, dict) or set(value) - {"window","visible","count","editor","body"}:
            raise ValueError("验收条件格式无效")
        count = value.get("count", 0)
        labels = value.get("visible", [])
        window = value.get("window", "")
        editor = value.get("editor", "")
        body = value.get("body", False)
        if (type(count) is not int or not 0 <= count <= 100 or not isinstance(window,str)
                or editor not in ("", "notepad", "notepad++") or type(body) is not bool
                or not isinstance(labels,list) or any(not isinstance(s,str) or not s.strip() for s in labels)):
            raise ValueError("验收条件超出可验证范围")
        if not (window.strip() or labels or count or editor) or (editor or body) and not count:
            raise ValueError("缺少可验证的目标或采集数量")
        return cls(window.strip(),tuple(s.strip() for s in labels),count,editor,body)

    def missing(self, exe, title, elements, items, delivered):
        missing = []
        if self.window and self.window.casefold() not in f"{exe} {title}".casefold():
            missing.append("目标窗口 " + self.window)
        screen = "\n".join(str(el[1]) for el in elements).casefold()
        missing.extend("可见文字 " + s for s in self.visible if s.casefold() not in screen)
        if len(items) < self.count:
            missing.append(f"条目 {len(items)}/{self.count}")
        if self.editor and delivered != self.editor:
            missing.append("编辑器中打开结果文件")
        return missing


def grounded(text, evidence):
    """OCR 换行和多余空格不影响引用匹配。"""
    compact = lambda s: re.sub(r"\s+", "", s)
    needle = compact(text)
    return bool(needle) and any(needle in compact(part) for part in evidence)


def clipboard_sample(text):
    """给规划器行号和有界样本，原文保留在本机，用行号提取。"""
    lines = text.splitlines()
    indexes = list(range(min(45, len(lines))))
    indexes += list(range(max(45, len(lines) - 10), len(lines)))
    return [[i + 1, lines[i][:220]] for i in indexes]


def excerpt(lines, span):
    if not isinstance(span, list) or len(span) != 2 or any(type(n) is not int for n in span):
        return ""
    first, last = span
    return "\n".join(lines[first-1:last]).strip() if 1 <= first <= last <= len(lines) else ""
