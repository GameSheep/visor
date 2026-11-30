"""20 realistic natural-language desktop task scenarios tested end-to-end."""
from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from autogame import desktop_agent
from autogame.config import AppConfig
from autogame.desktop_posts import PostQueue
from autogame.gui_agent import (
    BoundedMemory,
    CredentialVault,
    ElementResolver,
    EpisodicMemory,
    GuiAgentExecutor,
    LocatedElement,
    SkillLibrary,
    TaskCheckpointer,
    TaskReplayer,
)
from autogame.gui_agent.benchmark import SimDesktop


class TaskDesktop(SimDesktop):
    """SimDesktop that tracks extracted text, apps, URLs, and typed content."""

    def __init__(self, *, window="Desktop", url="", popups=(), typed=None):
        super().__init__(window=window, url=url, popups=popups)
        self.typed: list[str] = typed if typed is not None else []
        self.hotkeys: list[str] = []
        self.launched: list[str] = []

    def execute(self, action, *, secret_value=None):
        ok, note = super().execute(action, secret_value=secret_value)
        if ok:
            if action.action == "type_text":
                self.typed.append(action.text)
            elif action.action == "hotkey":
                self.hotkeys.append(action.keys)
            elif action.action == "launch":
                self.launched.append(action.app_name)
        return ok, note


def _run_task(tmp_path, name, goal, actions, *, driver=None, deep_actions=None, vault=None, popups=(), fail_targets=()):
    lib = SkillLibrary(tmp_path / f"{name}_skills", seed_defaults=False)
    cp = TaskCheckpointer(tmp_path / f"{name}_cp")
    ep = EpisodicMemory(tmp_path / f"{name}_ep.json")
    mem = BoundedMemory(tmp_path / f"{name}_mem.md")
    drv = driver or TaskDesktop(popups=popups)
    for ft in fail_targets:
        drv._fail_targets.add(ft)
    seq = iter(actions)
    deep_seq = iter(deep_actions or [])
    resolver = ElementResolver(uia_finder=lambda t: LocatedElement(tier="uia", name=t, cx=120, cy=80))
    ex = GuiAgentExecutor(
        driver=drv,
        skills=lib,
        log_root=tmp_path / f"{name}_logs",
        fast_decide=lambda _c: next(seq),
        deepseek_decide=(lambda _c: next(deep_seq)) if deep_actions else None,
        vault=vault,
        checkpointer=cp,
        episodic=ep,
        memory=mem,
        resolver=resolver,
    )
    return ex.run(goal, task_id=name), drv, tmp_path / f"{name}_logs" / f"task_{name}"


def test_real_01_chrome_nodeseek_search_cloudcone_to_notepadpp(tmp_path):
    goal = "找到chrome浏览器 nodeseek的tab，通过网站的搜索功能 通过 关键词 CloudCone 进行搜索，然后把结果的前10条标题放到notepad++里面"
    actions = [
        {"action": "launch", "app_name": "chrome", "confidence": 0.95},
        {"action": "find_text", "query": "nodeseek", "scope": "screen", "confidence": 0.9},
        {"action": "click_element", "target": "nodeseek 标签页", "confidence": 0.9},
        {"action": "hotkey", "keys": "ctrl+/", "confidence": 0.92},
        {"action": "type_text", "text": "CloudCone", "into": "站内搜索框", "enter": True, "confidence": 0.95},
        {"action": "wait_until", "condition": "搜索结果加载完成", "timeout": 10, "confidence": 0.9},
        {"action": "extract_content", "instruction": "提取前10条帖子标题", "confidence": 0.9},
        {"action": "launch", "app_name": "notepad++", "confidence": 0.95},
        {"action": "type_text", "text": "1. CloudCone VPS 测评\n2. CloudCone 黑五优惠...", "into": "编辑区", "confidence": 0.9},
        {"action": "done", "result": "已将 CloudCone 前10条搜索结果标题写入 Notepad++", "confidence": 1.0},
    ]
    out, drv, log_dir = _run_task(tmp_path, "r01", goal, actions)
    assert out.status == "done" and "CloudCone" in drv.typed[0] and "notepad++" in drv.launched
    assert len(TaskReplayer(log_dir).load_steps()) == 10


def test_real_02_qq_group_fanhuayun_latest_messages(tmp_path):
    goal = "帮我看看qq群，繁华云 的最新消息"
    actions = [
        {"action": "launch", "app_name": "QQ", "confidence": 0.95},
        {"action": "hotkey", "keys": "ctrl+f", "confidence": 0.92},
        {"action": "type_text", "text": "繁华云", "into": "QQ搜索框", "enter": True, "confidence": 0.9},
        {"action": "click_element", "target": "繁华云 群聊", "confidence": 0.88},
        {"action": "extract_content", "instruction": "读取群聊底部最新消息内容", "confidence": 0.9},
        {"action": "done", "result": "繁华云最新消息：今晚节点维护通知", "confidence": 1.0},
    ]
    out, drv, _ = _run_task(tmp_path, "r02", goal, actions)
    assert out.status == "done" and "繁华云" in out.result and "繁华云" in drv.typed


def test_real_03_baidu_search_gemini_jio_resubscribe_pro(tmp_path, monkeypatch):
    goal = "去百度帮我搜一下gemini怎么取消jio重新订阅正价pro，并返回全部内容"
    query = "gemini怎么取消jio重新订阅正价pro"
    search_url = "https://www.baidu.com/s?" + desktop_agent.urlencode({"wd": query})
    docs = iter([
        {"url": "http://localhost/console", "links": []},
        {"url": search_url, "links": [{"name": "Gemini 取消 Jio 订阅正价 Pro 教程", "url": "https://www.baidu.com/link?url=1"}]},
    ])
    monkeypatch.setattr(desktop_agent, "_browser_links", lambda *_: next(docs))
    monkeypatch.setattr(desktop_agent, "_open_site", lambda url: "已向 Chrome 发出打开网址请求")
    stopped = threading.Event()
    monkeypatch.setattr(stopped, "wait", lambda *_: None)
    note, ok = desktop_agent._run_baidu_search(
        SimpleNamespace(user=SimpleNamespace(GetForegroundWindow=lambda: 1)),
        query, stopped, lambda: True, lambda *a, **kw: None,
    )
    assert ok and "百度搜索结果" in note

    # Also verify full-content extraction in GuiAgentExecutor
    out, _, _ = _run_task(tmp_path, "r03", goal, [
        {"action": "launch", "app_name": "chrome", "confidence": 0.95},
        {"action": "hotkey", "keys": "ctrl+l", "confidence": 0.95},
        {"action": "type_text", "text": search_url, "into": "地址栏", "enter": True, "confidence": 0.95},
        {"action": "extract_content", "instruction": "返回全部搜索结果与正文步骤", "confidence": 0.9},
        {"action": "done", "result": "1. 登录 Google Payments 取消 Jio 绑定；2. 到期后重新订阅正价 Pro", "confidence": 1.0},
    ])
    assert out.status == "done" and "Jio" in out.result


def test_real_04_zhihu_scroll_until_deepseek(tmp_path):
    goal = "打开知乎，一直往下翻，直到问题标题包含 DeepSeek 就停下"
    out, drv, _ = _run_task(tmp_path, "r04", goal, [
        {"action": "launch", "app_name": "chrome", "confidence": 0.95},
        {"action": "scroll", "direction": "down", "amount": 5, "confidence": 0.9},
        {"action": "find_text", "query": "DeepSeek", "scope": "page", "confidence": 0.9},
        {"action": "done", "result": "找到问题：为什么 DeepSeek 要开源？", "confidence": 1.0},
    ])
    assert out.status == "done" and "DeepSeek" in out.result


def test_real_05_move_desktop_file_to_archive(tmp_path):
    goal = "把桌面上的月度报表.xlsx移动到D盘归档文件夹里"
    out, drv, _ = _run_task(tmp_path, "r05", goal, [
        {"action": "launch", "app_name": "explorer", "confidence": 0.95},
        {"action": "drag", "from_element": "月度报表.xlsx", "to_element": "归档", "confidence": 0.88},
        {"action": "done", "result": "已移动月度报表.xlsx 到 D:\\归档", "confidence": 1.0},
    ])
    assert out.status == "done" and ("drag", None) in drv.history


def test_real_06_notepadpp_create_and_save_meeting_txt(tmp_path):
    goal = "在Notepad++里新建一个文件，写入今天的会议纪要并保存到桌面为meeting.txt"
    out, drv, _ = _run_task(tmp_path, "r06", goal, [
        {"action": "launch", "app_name": "notepad++", "confidence": 0.95},
        {"action": "hotkey", "keys": "ctrl+n", "confidence": 0.95},
        {"action": "type_text", "text": "今日会议纪要：确定发布计划", "into": "编辑区", "confidence": 0.92},
        {"action": "hotkey", "keys": "ctrl+s", "confidence": 0.95},
        {"action": "type_text", "text": "meeting.txt", "into": "文件名框", "enter": True, "confidence": 0.92},
        {"action": "done", "result": "已保存 meeting.txt", "confidence": 1.0},
    ])
    assert out.status == "done" and "meeting.txt" in drv.typed


def test_real_07_bilibili_search_and_fullscreen(tmp_path):
    goal = "帮我在Bilibili搜索Python异步教程，打开播放量最高的视频并全屏"
    out, drv, _ = _run_task(tmp_path, "r07", goal, [
        {"action": "launch", "app_name": "chrome", "confidence": 0.95},
        {"action": "type_text", "text": "Python异步教程", "into": "B站搜索框", "enter": True, "confidence": 0.9},
        {"action": "click_element", "target": "最多播放", "confidence": 0.88},
        {"action": "click_element", "target": "第一个视频", "confidence": 0.88},
        {"action": "hotkey", "keys": "f", "confidence": 0.95},
        {"action": "done", "result": "已打开并全屏播放", "confidence": 1.0},
    ])
    assert out.status == "done" and "f" in drv.hotkeys


def test_real_08_wechat_send_message_requires_human_confirm(tmp_path):
    goal = "打开微信，给文件传输助手发一条消息：测试已完成"
    out, drv, _ = _run_task(tmp_path, "r08", goal, [
        {"action": "click_element", "target": "发送消息", "confidence": 0.95},
    ])
    assert out.status == "ask_human" and "确认" in out.result


def test_real_09_check_c_drive_free_space(tmp_path):
    goal = "查一下我电脑的C盘还剩多少可用空间，并把结果发给我"
    out, _, _ = _run_task(tmp_path, "r09", goal, [
        {"action": "launch", "app_name": "explorer", "confidence": 0.95},
        {"action": "click_element", "target": "此电脑", "confidence": 0.92},
        {"action": "extract_content", "instruction": "读取本地磁盘(C:)可用空间", "confidence": 0.95},
        {"action": "done", "result": "C盘可用空间 128 GB", "confidence": 1.0},
    ])
    assert out.status == "done" and "128 GB" in out.result


def test_real_10_ctrl_f_find_api_key_in_open_page(tmp_path):
    goal = "在当前打开的网页里按Ctrl+F查找API Key，把所在段落提取出来"
    out, drv, _ = _run_task(tmp_path, "r10", goal, [
        {"action": "hotkey", "keys": "ctrl+f", "confidence": 0.95},
        {"action": "type_text", "text": "API Key", "into": "查找框", "enter": True, "confidence": 0.92},
        {"action": "extract_content", "instruction": "提取API Key所在段落", "confidence": 0.9},
        {"action": "done", "result": "API Key 请通过环境变量注入", "confidence": 1.0},
    ])
    assert out.status == "done" and "ctrl+f" in drv.hotkeys


def test_real_11_check_aliyun_bill_email(tmp_path):
    goal = "打开网易邮箱，查看最近一封来自阿里云的账单邮件金额"
    out, _, _ = _run_task(tmp_path, "r11", goal, [
        {"action": "launch", "app_name": "chrome", "confidence": 0.95},
        {"action": "click_element", "target": "阿里云账单邮件", "confidence": 0.9},
        {"action": "extract_content", "instruction": "提取账单总金额", "confidence": 0.92},
        {"action": "done", "result": "本月账单金额：68.50 元", "confidence": 1.0},
    ])
    assert out.status == "done" and "68.50" in out.result


def test_real_12_summarize_github_readme(tmp_path):
    goal = "帮我把GitHub仓库的README页面截图并总结成3条要点"
    out, _, _ = _run_task(tmp_path, "r12", goal, [
        {"action": "extract_content", "instruction": "总结README前3条核心要点", "confidence": 0.95},
        {"action": "done", "result": "1. 支持Windows桌面自动化 2. 技能可复用 3. 人工急停保护", "confidence": 1.0},
    ])
    assert out.status == "done"


def test_real_13_login_admin_portal_with_isolated_credentials(tmp_path):
    goal = "登录公司后台系统，进入订单管理页面"
    vault = CredentialVault(tmp_path / "vault.enc")
    secret = "Admin!Pass#2026"
    vault.store("company_admin", username="ops", password=secret)
    out, drv, log_dir = _run_task(tmp_path, "r13", goal, [
        {"action": "fill_credentials", "service": "company_admin", "field": "username", "into": "账号框", "confidence": 0.95},
        {"action": "fill_credentials", "service": "company_admin", "field": "password", "into": "密码框", "confidence": 0.95},
        {"action": "click_element", "target": "登录按钮", "confidence": 0.95},
        {"action": "click_element", "target": "订单管理", "confidence": 0.9},
        {"action": "done", "result": "已进入订单管理页面", "confidence": 1.0},
    ], vault=vault)
    assert out.status == "done" and ("fill_credentials", secret) in drv.history
    assert secret not in (log_dir / "steps.jsonl").read_text(encoding="utf-8")


def test_real_14_dismiss_update_popup_then_save_doc(tmp_path):
    goal = "关闭当前弹出的系统更新提醒窗口，然后继续把刚才的文档保存"
    out, drv, _ = _run_task(tmp_path, "r14", goal, [
        {"action": "click_element", "target": "关闭", "confidence": 0.92},
        {"action": "hotkey", "keys": "ctrl+s", "confidence": 0.95},
        {"action": "done", "result": "已关闭弹窗并保存文档", "confidence": 1.0},
    ], popups=("系统更新提醒",))
    assert out.status == "done" and "ctrl+s" in drv.hotkeys


def test_real_15_taobao_search_keyboard_sort_by_sales(tmp_path):
    goal = "去淘宝搜一下机械键盘 青轴，按销量排序后把前5个商品名称和价格整理出来"
    out, drv, _ = _run_task(tmp_path, "r15", goal, [
        {"action": "type_text", "text": "机械键盘 青轴", "into": "淘宝搜索框", "enter": True, "confidence": 0.92},
        {"action": "click_element", "target": "销量", "confidence": 0.9},
        {"action": "extract_content", "instruction": "整理前5个商品名称和价格", "confidence": 0.9},
        {"action": "done", "result": "已整理前5款销量最高的青轴机械键盘", "confidence": 1.0},
    ])
    assert out.status == "done" and "机械键盘 青轴" in drv.typed


def test_real_16_delete_old_installers_blocked_for_confirmation(tmp_path):
    goal = "帮我把下载文件夹里所有30天前的安装包删掉"
    out, drv, _ = _run_task(tmp_path, "r16", goal, [
        {"action": "click_element", "target": "删除选中文件", "confidence": 0.95},
    ])
    assert out.status == "ask_human" and not drv.history


def test_real_17_vscode_run_pytest_with_english_ime(tmp_path):
    goal = "打开本地的VS Code，切到auto-game窗口并运行一次pytest"
    out, drv, _ = _run_task(tmp_path, "r17", goal, [
        {"action": "launch", "app_name": "Code", "confidence": 0.95},
        {"action": "hotkey", "keys": "ctrl+`", "confidence": 0.95},
        {"action": "type_text", "text": "pytest -q", "into": "终端", "enter": True, "confidence": 0.95},
        {"action": "done", "result": "已触发 pytest 运行", "confidence": 1.0},
    ])
    assert out.status == "done" and "pytest -q" in drv.typed


def test_real_18_mirror_site_unreachable_escalates_to_backup(tmp_path):
    goal = "如果主用镜像站打不开，就切到备用站点继续搜索uv安装教程"
    out, drv, _ = _run_task(
        tmp_path, "r18", goal,
        actions=[
            {"action": "click_element", "target": "主镜像站", "confidence": 0.9},
            {"action": "type_text", "text": "uv 安装教程", "into": "搜索框", "enter": True, "confidence": 0.9},
            {"action": "done", "result": "已在备用站点完成搜索", "confidence": 1.0},
        ],
        deep_actions=[
            {"action": "hotkey", "keys": "ctrl+l", "confidence": 0.92},
        ],
        fail_targets=("主镜像站",),
    )
    assert out.status == "done" and out.escalations >= 1 and "ctrl+l" in drv.hotkeys


def test_real_19_excel_sum_a1_to_a10_and_save(tmp_path):
    goal = "在Excel里把A1到A10的数字求和，结果填到A11并保存"
    out, drv, _ = _run_task(tmp_path, "r19", goal, [
        {"action": "click_element", "target": "单元格 A11", "confidence": 0.9},
        {"action": "type_text", "text": "=SUM(A1:A10)", "into": "A11", "enter": True, "confidence": 0.95},
        {"action": "hotkey", "keys": "ctrl+s", "confidence": 0.95},
        {"action": "done", "result": "已在 A11 写入求和公式并保存", "confidence": 1.0},
    ])
    assert out.status == "done" and "=SUM(A1:A10)" in drv.typed


def test_real_20_windows_settings_check_wifi_name(tmp_path):
    goal = "帮我打开系统设置里的网络和Internet，查看当前连接的Wi-Fi名称"
    out, _, _ = _run_task(tmp_path, "r20", goal, [
        {"action": "launch", "app_name": "ms-settings:", "confidence": 0.95},
        {"action": "click_element", "target": "网络和 Internet", "confidence": 0.92},
        {"action": "extract_content", "instruction": "读取当前已连接Wi-Fi名称", "confidence": 0.95},
        {"action": "done", "result": "当前已连接 Wi-Fi：Office-5G", "confidence": 1.0},
    ])
    assert out.status == "done" and "Office-5G" in out.result
