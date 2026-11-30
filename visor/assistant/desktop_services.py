"""用户配置的 IMAP、SMTP、Telegram 连接和网页搜索。"""
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from html.parser import HTMLParser
import imaplib
import json
import re
import smtplib
import ssl
import xml.etree.ElementTree as ET
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import httpx


class TextParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.hidden += 1
        if tag in ("br", "p", "div", "li"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.hidden = max(0, self.hidden - 1)

    def handle_data(self, text):
        if not self.hidden:
            self.parts.append(text)


def plain(html):
    parser = TextParser()
    parser.feed(html)
    return "".join(parser.parts).strip()


def search_web(query):
    r = httpx.get("https://www.bing.com/search", params={"q": query, "format": "rss"},
                  timeout=12, follow_redirects=True)
    r.raise_for_status()
    results = []
    for item in ET.fromstring(r.content).findall("./channel/item"):
        link = item.findtext("link", "")
        if link.startswith(("https://", "http://")):
            results.append(f"{len(results)+1}. {item.findtext('title','')}\n{plain(item.findtext('description',''))}\n{link}")
        if len(results) == 5:
            break
    return "\n\n".join(results) or "搜索服务没有返回结果。"


def search_game_guide(topic):
    """Search online game guides/walkthroughs and format actionable results."""
    clean = str(topic or "").strip()
    if not clean:
        raise ValueError("请说明要查找攻略的游戏或关卡名称")
    query = clean if any(k in clean for k in ("攻略", "教程", "配装", "加点", "打法", "guide")) else f"{clean} 攻略"
    body = search_web(query)
    if body == "搜索服务没有返回结果。":
        return f"暂未搜到「{clean}」的相关攻略，请尝试换更具体的游戏名或任务名。"
    return (
        f"【游戏攻略检索：{clean}】\n{body}\n\n"
        "提示：说“保存攻略到<游戏名>”可写入游戏玩法说明，供 F8 自动玩游戏时参考。"
    )


def required(cfg, section, keys):
    entry = cfg.get(section) or {}
    if any(not entry.get(k) for k in keys):
        raise ValueError(f"请在 desktop.local.yaml 填写 {section} 的 " + "、".join(keys))
    return entry


def imap_command(result):
    status, value = result
    if status != "OK":
        raise ValueError("邮件服务未完成读取请求")
    return value


def mail(cfg, *, unread=False, today=False, important=False, ref=None):
    from datetime import date, timedelta
    from email.utils import parsedate_to_datetime
    c = required(cfg, "imap", ["host", "user", "password"])
    with imaplib.IMAP4_SSL(c["host"], int(c.get("port", 993)), timeout=15,
                          ssl_context=ssl.create_default_context()) as box:
        box.login(c["user"], c["password"])
        imap_command(box.select("INBOX", readonly=True))
        validity = (box.response("UIDVALIDITY")[1] or [None])[0]
        if not validity:
            raise ValueError("邮件服务未返回邮箱版本")
        epoch = validity.decode()
        if ref:
            if ref[:3] != (c["host"], c["user"], epoch):
                raise ValueError("邮箱已变化，请重新列出邮件")
            ids = [ref[3]]
        else:
            conditions = ["UNSEEN" if unread else "ALL"]
            if important:
                conditions.append("FLAGGED")
            if today:
                # IMAP 日期使用英文月份；读取时再按用户本机时区筛选。
                yesterday = date.today() - timedelta(days=1)
                months = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
                conditions += ["SINCE", f"{yesterday.day}-{months[yesterday.month-1]}-{yesterday.year}"]
            ids = imap_command(box.uid("search", None, *conditions))[0].split()[-50:][::-1]
        rows = []
        for uid in ids:
            spec = "(BODY.PEEK[]<0.524288>)" if ref else "(BODY.PEEK[HEADER.FIELDS (FROM SUBJECT DATE)])"
            data = imap_command(box.uid("fetch", uid, spec))
            raw = next((v[1] for v in data if isinstance(v,tuple)), None)
            if raw is None:
                continue
            msg = BytesParser(policy=policy.default).parsebytes(raw)
            if ref:
                part = msg.get_body(preferencelist=("plain","html"))
                if not part:
                    return "这封邮件没有可读取的正文。"
                body = part.get_content()
                if part.get_content_subtype() == "html":
                    body = plain(body)
                return f"{msg.get('Subject','（无主题）')}\n{body[:10000]}" + ("\n（正文已截取）" if len(body)>10000 or len(raw)>=524288 else "")
            when = msg.get("Date")
            if today:
                try:
                    if parsedate_to_datetime(str(when)).astimezone().date() != date.today():
                        continue
                except (ValueError, TypeError, OverflowError):
                    continue
            rows.append(((c["host"],c["user"],epoch,uid), f"{msg.get('From','')} ｜ {msg.get('Subject','（无主题）')}"))
            if len(rows) >= 10:
                break
        if ref:
            raise ValueError("邮件已移动或删除，请重新列出邮件")
        return rows


def mail_reply_info(cfg, ref):
    """Fetch reply-to/from address and subject for a previously listed email ref."""
    from email.utils import parseaddr
    c = required(cfg, "imap", ["host", "user", "password"])
    with imaplib.IMAP4_SSL(c["host"], int(c.get("port", 993)), timeout=15,
                          ssl_context=ssl.create_default_context()) as box:
        box.login(c["user"], c["password"])
        imap_command(box.select("INBOX", readonly=True))
        validity = (box.response("UIDVALIDITY")[1] or [None])[0]
        if not validity:
            raise ValueError("邮件服务未返回邮箱版本")
        epoch = validity.decode()
        if ref[:3] != (c["host"], c["user"], epoch):
            raise ValueError("邮箱已变化，请重新列出邮件")
        data = imap_command(box.uid("fetch", ref[3], "(BODY.PEEK[HEADER.FIELDS (REPLY-TO FROM SUBJECT)])"))
        raw = next((v[1] for v in data if isinstance(v, tuple)), None)
        if raw is None:
            raise ValueError("邮件已移动或删除，请重新列出邮件")
        msg = BytesParser(policy=policy.default).parsebytes(raw)
        _, addr = parseaddr(str(msg.get("Reply-To") or msg.get("From") or ""))
        if not addr or "@" not in addr:
            raise ValueError("未能解析该邮件的发件人地址")
        subject = str(msg.get("Subject") or "（无主题）").strip()
        if not subject.casefold().startswith("re:"):
            subject = f"Re: {subject}"
        return addr, subject


def destination(cfg, person, channel):
    contacts = cfg.get("contacts") or {}
    target = (contacts.get(person) or {}).get(channel)
    if channel == "email" and not target and re.fullmatch(r"[^\s<>@,;]+@[^\s<>@,;]+\.[^\s<>@,;]+",person):
        target = person
    if not target:
        raise ValueError(f"请先在 desktop.local.yaml 的 contacts 为「{person}」配置 {channel} 收件地址")
    return str(target)


def deliver(cfg, channel, target, text, *, subject=None):
    if channel == "telegram":
        c = required(cfg, "telegram", ["bot_token"])
        # Token 位于 Telegram URL 中。避免 httpx INFO 记录请求地址。
        request = Request(f"https://api.telegram.org/bot{c['bot_token']}/sendMessage",
                          data=json.dumps({"chat_id":target,"text":text}).encode(),
                          headers={"Content-Type":"application/json"})
        try:
            with urlopen(request, timeout=15) as response:
                accepted = json.load(response).get("ok")
        except HTTPError as exc:
            if 400 <= exc.code < 500:
                raise ValueError("Telegram 拒绝投递") from exc
            raise
        if not accepted:
            raise ValueError("Telegram 未确认发送，请检查机器人权限及 chat_id")
        return
    c = required(cfg, "smtp", ["host","user","password"])
    msg = EmailMessage()
    msg["From"] = c["user"]
    msg["To"] = target
    msg["Subject"] = (str(subject).strip()[:120] if subject else text.splitlines()[0][:60])
    msg.set_content(text)
    context = ssl.create_default_context()
    if c.get("starttls"):
        smtp = smtplib.SMTP(c["host"], int(c.get("port",587)), timeout=15)
    else:
        smtp = smtplib.SMTP_SSL(c["host"], int(c.get("port",465)), timeout=15, context=context)
    with smtp:
        if c.get("starttls"):
            smtp.starttls(context=context)
        smtp.login(c["user"], c["password"])
        if smtp.send_message(msg):
            raise ValueError("SMTP 服务拒绝了收件地址")
