"""Structured high-level GUI agent action space, confidence routing, and credential isolation."""
from __future__ import annotations

import base64
import enum
import hashlib
import hmac
import json
import os
import re
import secrets
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class RiskLevel(str, enum.Enum):
    SAFE = "SAFE"
    CONFIRM_REQUIRED = "CONFIRM_REQUIRED"
    BLOCKED = "BLOCKED"


_BLOCKED_PATTERNS = (
    re.compile(r"\bformat\s+[a-z]:", re.IGNORECASE),
    re.compile(r"\bdiskpart\b", re.IGNORECASE),
    re.compile(r"\bvssadmin\s+delete\s+shadows\b", re.IGNORECASE),
    re.compile(r"\breg\s+delete\s+hklm\b", re.IGNORECASE),
    re.compile(r"\brm\s+-rf\s+(/|~|\.\.|c:\\windows)", re.IGNORECASE),
    re.compile(r"\b(csrss|lsass|smss|wininit|winlogon)\.exe\b", re.IGNORECASE),
)

ActionName = Literal[
    "click_element",
    "double_click",
    "right_click",
    "type_text",
    "hotkey",
    "key_hold",
    "key_sequence",
    "scroll",
    "drag",
    "wait_until",
    "launch",
    "find_text",
    "extract_content",
    "system_info",
    "web_search",
    "office_tool",
    "game_hud",
    "code_act",
    "call_code_agent",
    "load_skill",
    "ask_human",
    "done",
    "fill_credentials",
]

_FORBIDDEN_COORD_KEYS = frozenset({"x", "y", "cx", "cy", "px", "py", "coord", "coords", "point", "pos", "position"})

_SENSITIVE_KEYWORDS = (
    "删除", "清空", "移除", "格式化", "卸载",
    "发送", "提交订单", "转账", "付款", "支付", "购买", "下单",
    "修改系统设置", "修改密码", "关闭防火墙", "注册表",
    "delete", "remove", "format", "send", "pay", "payment", "purchase", "system settings",
)

ACTION_CATALOG_TEXT = """可用动作清单（禁止输出像素坐标，必须包含 confidence: 0.0~1.0）：
1. click_element: {"action":"click_element","target":"元素名","fallback":"hotkey:...","confidence":0.9}
2. double_click: {"action":"double_click","target":"文件/图标/列表项名","confidence":0.9}
3. right_click: {"action":"right_click","target":"目标元素名（打开右键菜单）","confidence":0.9}
4. type_text: {"action":"type_text","text":"文本","into":"输入框","enter":false,"confidence":0.9}
5. hotkey: {"action":"hotkey","keys":"ctrl+l","confidence":0.95}
6. key_hold: {"action":"key_hold","keys":"w","timeout":1.0,"confidence":0.9}  # 游戏持续走位/冲刺/蓄力（自动安全松键）
7. key_sequence: {"action":"key_sequence","keys":"q,w,e,r","confidence":0.9}  # 游戏技能连招序列（自然节奏）
8. scroll: {"action":"scroll","direction":"down|up","amount":3,"confidence":0.9}
9. drag: {"action":"drag","from_element":"源元素","to_element":"目标元素","confidence":0.85}
10. wait_until: {"action":"wait_until","condition":"元素出现|画面稳定|秒数","timeout":15,"confidence":0.9}
11. launch: {"action":"launch","app_name":"chrome|wechat|qq|dingtalk|feishu|word|excel|powerpoint|notepad++|explorer|steam|ms-settings:...","confidence":0.95}
12. find_text: {"action":"find_text","query":"关键词","scope":"page|screen|tabs","confidence":0.9}
13. extract_content: {"action":"extract_content","instruction":"提取指令","confidence":0.9}
14. system_info: {"action":"system_info","query":"time|overview|cpu|memory|disk|network|battery|processes|windows|clipboard","confidence":0.98}
15. web_search: {"action":"web_search","query":"搜索词或游戏攻略主题","scope":"web|guide","confidence":0.92}
16. office_tool: {"action":"office_tool","scope":"read_doc|analyze_table|find_files|organize_preview|calc|create_report","target":"文件路径或目录","query":"关键词/算式/周报类型","text":"正文要点","confidence":0.95}
17. game_hud: {"action":"game_hud","scope":"hud|presets|detect_games","confidence":0.95}  # 游戏画面状态/血蓝条估算/运行游戏检测/键位方案
18. code_act: {"action":"code_act","language":"python|powershell","code":"简短可执行的Python或PowerShell脚本（打印关键结果到stdout）","target":"脚本用途简述","timeout":20,"confidence":0.92}  # 单步脚本（本地文件/pytest/镜像探测/表格计算，自动安全审计并沉淀为代码技能）
19. call_code_agent: {"action":"call_code_agent","instruction":"交给专用多轮自调试 CodeAgent 完成的完整子任务说明","timeout":60,"confidence":0.95}  # Agent-S3/CoAct-1 模式：多轮无截图高速代码探索→报错自愈→核验完成，并把结果写入共享黑板
20. load_skill: {"action":"load_skill","target":"技能索引中的技能名（按需查看完整SOP）","confidence":0.98}
21. fill_credentials: {"action":"fill_credentials","service":"站点或账号名","field":"password|username","into":"输入框","confidence":0.9}
22. ask_human: {"action":"ask_human","question":"需要人类确认或协助的问题","confidence":1.0}
23. done: {"action":"done","result":"最终结果","confidence":1.0}

confidence 路由规则：
- confidence >= 0.8：直接执行
- 0.5 <= confidence < 0.8：执行并加强截图验证
- confidence < 0.5：不执行，直接升级 DeepSeek 决策"""


class AgentAction(BaseModel):
    """Structured GUI action without raw pixel coordinates."""

    action: ActionName
    confidence: float = Field(..., ge=0.0, le=1.0)
    target: str = ""
    fallback: str = ""
    text: str = ""
    into: str = ""
    enter: bool = False
    keys: str = ""
    direction: str = "down"
    amount: int = 3
    from_element: str = ""
    to_element: str = ""
    condition: str = ""
    timeout: float = 10.0
    app_name: str = ""
    query: str = ""
    scope: str = "page"
    instruction: str = ""
    question: str = ""
    result: str = ""
    service: str = ""
    field: str = "password"
    code: str = ""
    language: str = "python"
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _reject_raw_coordinates(cls, data: Any) -> Any:
        if isinstance(data, dict):
            bad = _FORBIDDEN_COORD_KEYS.intersection(k.lower() for k in data)
            if bad:
                raise ValueError(f"模型禁止直接输出像素坐标字段: {sorted(bad)}")
            # Also reject coordinate pairs embedded in target strings like "(120, 340)" or "120,340"
            for key in ("target", "from_element", "to_element"):
                val = str(data.get(key) or "").strip()
                if re.fullmatch(r"\(?\s*\d+\s*[,，]\s*\d+\s*\)?", val):
                    raise ValueError(f"模型禁止在 {key} 中输出像素坐标: {val}")
        return data

    def signature(self) -> str:
        """Stable key used to detect consecutive identical failures."""
        code_sig = hashlib.sha256(self.code.strip().encode("utf-8")).hexdigest()[:12] if self.code else ""
        return json.dumps(
            {
                "action": self.action,
                "target": self.target,
                "from_element": self.from_element,
                "to_element": self.to_element,
                "text": self.text if self.action != "fill_credentials" else "",
                "keys": self.keys,
                "app_name": self.app_name,
                "query": self.query,
                "service": self.service,
                "language": self.language if self.action == "code_act" else "",
                "code_sig": code_sig,
                "instruction": self.instruction[:80] if self.action == "call_code_agent" else "",
            },
            ensure_ascii=False,
            sort_keys=True,
        )


def route_confidence(confidence: float) -> Literal["direct", "strict_verify", "escalate"]:
    """Route action execution based on Section 2 confidence thresholds."""
    if confidence >= 0.8:
        return "direct"
    if confidence >= 0.5:
        return "strict_verify"
    return "escalate"


def classify_risk(action: AgentAction) -> tuple[RiskLevel, str]:
    """3-tier risk classification (SAFE / CONFIRM_REQUIRED / BLOCKED)."""
    if action.action == "code_act":
        from .codeact import audit_code_risk
        return audit_code_risk(action.code, action.language)
    if action.action in (
        "ask_human",
        "done",
        "extract_content",
        "find_text",
        "wait_until",
        "scroll",
        "system_info",
        "web_search",
        "office_tool",
        "game_hud",
        "call_code_agent",
        "load_skill",
    ):
        return RiskLevel.SAFE, ""
    haystack = " ".join(
        [
            action.action,
            action.target,
            action.from_element,
            action.to_element,
            action.text,
            action.keys,
            action.instruction,
            action.query,
            action.app_name,
        ]
    )
    for pat in _BLOCKED_PATTERNS:
        if pat.search(haystack):
            return RiskLevel.BLOCKED, f"命中高危禁止规则（{pat.pattern}）"
    low = haystack.casefold()
    for kw in _SENSITIVE_KEYWORDS:
        if kw in low:
            return RiskLevel.CONFIRM_REQUIRED, f"检测到敏感操作关键词「{kw}」"
    if action.keys.casefold().replace(" ", "") in {"del", "delete", "shift+delete", "ctrl+enter"}:
        return RiskLevel.CONFIRM_REQUIRED, f"检测到敏感快捷键「{action.keys}」"
    return RiskLevel.SAFE, ""


def is_sensitive_action(action: AgentAction) -> str | None:
    """Return a reason if the action requires mandatory human confirmation."""
    level, reason = classify_risk(action)
    return reason if level in (RiskLevel.CONFIRM_REQUIRED, RiskLevel.BLOCKED) else None


class CredentialVault:
    """Isolated authenticated credential store; secrets never enter prompts or logs."""

    def __init__(self, path: str | Path, key_path: str | Path | None = None) -> None:
        self.path = Path(path)
        self.key_path = Path(key_path) if key_path else self.path.with_suffix(".key")

    def _master_key(self) -> bytes:
        if self.key_path.exists():
            return base64.urlsafe_b64decode(self.key_path.read_bytes().strip())
        self.key_path.parent.mkdir(parents=True, exist_ok=True)
        key = secrets.token_bytes(32)
        self.key_path.write_bytes(base64.urlsafe_b64encode(key))
        if os.name != "nt":
            os.chmod(self.key_path, 0o600)
        return key

    def _keystream(self, key: bytes, nonce: bytes, length: int) -> bytes:
        blocks = []
        counter = 0
        while sum(len(b) for b in blocks) < length:
            blocks.append(hashlib.sha256(key + nonce + counter.to_bytes(4, "big")).digest())
            counter += 1
        return b"".join(blocks)[:length]

    def _encrypt(self, payload: dict[str, dict[str, str]]) -> str:
        key = self._master_key()
        nonce = secrets.token_bytes(16)
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        stream = self._keystream(key, nonce, len(raw))
        cipher = bytes(a ^ b for a, b in zip(raw, stream))
        mac = hmac.new(key, nonce + cipher, hashlib.sha256).digest()
        return json.dumps(
            {
                "v": 1,
                "nonce": base64.b64encode(nonce).decode("ascii"),
                "data": base64.b64encode(cipher).decode("ascii"),
                "mac": base64.b64encode(mac).decode("ascii"),
            }
        )

    def _decrypt(self) -> dict[str, dict[str, str]]:
        if not self.path.exists():
            return {}
        key = self._master_key()
        blob = json.loads(self.path.read_text(encoding="utf-8"))
        nonce = base64.b64decode(blob["nonce"])
        cipher = base64.b64decode(blob["data"])
        mac = base64.b64decode(blob["mac"])
        expected = hmac.new(key, nonce + cipher, hashlib.sha256).digest()
        if not hmac.compare_digest(mac, expected):
            raise ValueError("凭据库校验失败")
        stream = self._keystream(key, nonce, len(cipher))
        raw = bytes(a ^ b for a, b in zip(cipher, stream))
        return json.loads(raw.decode("utf-8"))

    def store(self, service: str, *, username: str = "", password: str = "") -> None:
        data = self._decrypt()
        data[service] = {"username": username, "password": password}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(self._encrypt(data), encoding="utf-8")

    def resolve(self, service: str, field: str = "password") -> str:
        data = self._decrypt()
        entry = data.get(service)
        if not entry or field not in entry:
            raise KeyError(f"未找到服务 {service} 的 {field} 凭据")
        return entry[field]

    def services(self) -> list[str]:
        return sorted(self._decrypt().keys())
