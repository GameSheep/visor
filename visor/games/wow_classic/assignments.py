"""Explicit field assignments driven by visible client controls and receipts."""

from __future__ import annotations

import re
from dataclasses import dataclass
from statistics import median

from visor.protocol import Command

from .operations import click


def money_in_copper(text: str) -> int | None:
    """Read an integer copper field or a complete amount with explicit denominations."""
    value = text.strip().lower()
    if re.fullmatch(r"[0-9]{1,9}", value):
        return int(value)
    match = re.fullmatch(
        r"(?:([0-9]{1,6})\s*[g金]\s*)?(?:([0-9]{1,2})\s*[s银]\s*)?(?:([0-9]{1,2})\s*[c¢铜])?",
        value,
    )
    if match and any(match.groups()):
        gold, silver, copper = (int(v or 0) for v in match.groups())
        return gold * 10000 + silver * 100 + copper
    return None


@dataclass
class FieldAction:
    label: str
    command: Command | None = None
    receipt: str | None = None
    terminal: bool = False
    travel: bool = False


# panel, opening control, item selector, final button. Identity and amount are
# checked on the final screen even if a selection was made several frames ago.
SERVICES = {
    "bank_deposit": ("bank", "banker", "bag_item", "deposit"),
    "bank_withdraw": ("bank", "banker", "bank_item", "withdraw"),
    "mail_receive": ("inbox", "mailbox", "letter", "take"),
    "mail_item": ("compose", "mailbox", "bag_item", "send"),
    "mail_gold": ("compose", "mailbox", "contact", "send"),
    "auction_buy": ("browse", "auctioneer", "listing", "buyout"),
    "auction_sell": ("auctions", "auctioneer", "bag_item", "create_auction"),
    "sort_bag": ("bags", "open_bags", "bag_item", "empty_slot"),
    "abandon": ("quest_log", "open_log", "quest_row", "confirm_abandon"),
    "learn_recipe": ("trainer", "trainer_npc", "recipe", "train"),
    "craft": ("craft", "open_profession", "recipe", "create"),
}


class FieldAssignments:
    """One supervised plan at a time. Every completed order needs a new visual receipt."""

    def __init__(self, orders: list[dict], protected=()):
        self.orders = orders
        self.protected = set(protected)
        self.index = 0
        self.pending: str | None = None
        self.last_action = ""
        self.last_sent = -float("inf")
        self.attempts = 0
        self.seen_loading = False
        self.entering = False
        ids = set()
        for order in orders:
            kind = order.get("kind")
            if kind not in (
                *SERVICES,
                "follow",
                "instance",
                "gather_route",
                "fish_cook",
            ):
                raise ValueError(f"未知作业类型 {kind}")
            if (
                not isinstance(order.get("id"), str)
                or not order["id"].strip()
                or order["id"] in ids
            ):
                raise ValueError("作业需要唯一且非空的 id")
            ids.add(order["id"])
            if kind in SERVICES and not order.get("item"):
                raise ValueError("作业缺少待核对物品、联系人或任务名")
            if kind in ("mail_gold", "mail_item") and not order.get("recipient"):
                raise ValueError("寄件需要明确收件人")
            if kind in ("auction_buy", "auction_sell", "mail_gold"):
                key = {
                    "auction_buy": "max_total",
                    "auction_sell": "min_total",
                    "mail_gold": "amount",
                }[kind]
                if type(order.get(key)) is not int or order[key] <= 0:
                    raise ValueError(f"{kind} 缺少正整数铜币参数 {key}")
            if kind in ("instance", "follow") and not order.get("leader"):
                raise ValueError("组队作业缺少队长名称")
            if kind == "gather_route" and not order.get("nodes"):
                raise ValueError("采集路线为空")
            if kind == "fish_cook" and not all(
                order.get(key) for key in ("fish", "water", "camp", "recipe", "output")
            ):
                raise ValueError("钓鱼烹饪需要鱼种、水域、营地、配方和产物")
            for key in ("reserve", "max_total", "min_total", "amount", "quantity"):
                if key in order and (type(order[key]) is not int or order[key] < 0):
                    raise ValueError("无效数量或铜币参数 " + key)
            if "price_samples" in order and (
                not isinstance(order["price_samples"], list)
                or not order["price_samples"]
                or any(type(p) is not int or p <= 0 for p in order["price_samples"])
            ):
                raise ValueError("参考价需要正整数铜币列表")
            if any(
                type(v) is not int or v <= 0
                for v in order.get("ingredients", {}).values()
            ):
                raise ValueError("制作材料数量必须为正整数")
            if "quantity" in order and order["quantity"] < 1:
                raise ValueError("作业数量必须为正整数")
            if (
                "max_total" in order
                and "min_total" in order
                and order["max_total"] < order["min_total"]
            ):
                raise ValueError("总价上限低于下限")
        self.harvested: dict[str, float] = {}
        self.node_wait: dict[str, float] = {}

    def sent(self, action: FieldAction, now: float) -> None:
        self.attempts = self.attempts + 1 if action.label == self.last_action else 1
        self.last_action, self.last_sent = action.label, now
        if action.receipt:
            self.pending = action.receipt
        if action.label == "enter_instance":
            self.entering = True

    def advance(self):
        self.index += 1
        self.pending = None
        self.entering = self.seen_loading = False
        self.attempts = 0
        self.last_action = ""
        self.last_sent = -float("inf")

    def step(
        self,
        snap,
        hits,
        readings: dict[str, str],
        nav,
        professions=None,
        *,
        frame_bgr=None,
        prev_bgr=None,
    ) -> FieldAction | None:
        if self.index >= len(self.orders):
            return FieldAction("作业完成", terminal=True)
        o = self.orders[self.index]
        kind, oid = o["kind"], o["id"]
        mode = snap.ui.screen_mode
        if mode == "loading" and self.entering:
            self.seen_loading = True
        panel = SERVICES[kind][0] if kind in SERVICES else None
        verified_panel = (
            mode == "service_panel"
            and panel
            and "panel:" + panel in hits
            and "panel_guard:" + panel in hits
        )
        if mode in (
            "unknown",
            "loading",
            "disconnected",
            "uncalibrated_hud",
            "stabilizing_world",
        ) or not (snap.ui.hud_visible or verified_panel):
            return FieldAction("等待可核对的作业界面")
        if (
            snap.self_state.in_combat is True
            or (snap.self_state.in_combat is None and not verified_panel)
            or snap.self_state.posture in ("dead", "ghost")
        ):
            return None
        if mode in ("chat_focus", "world_map", "release_spirit", "resurrect_popup"):
            return None
        if self.pending:
            if self.pending in hits:
                self.advance()
                return FieldAction("已核对作业回执")
            return FieldAction("等待作业回执 " + self.pending)
        if kind in SERVICES:
            action = self.service(o, snap, hits, readings)
            location = o.get("location")
            if (
                location
                and action.command is None
                and action.label.startswith("等待作业面板")
                and snap.ui.screen_mode == "world"
                and "at:" + location not in hits
            ):
                label, cmd = nav.travel(location, snap, hits)
                action = FieldAction(label, cmd, travel=True)
        elif kind == "gather_route":
            if "done:" + oid in hits:
                self.advance()
                return FieldAction("采集目标已达成")
            if snap.surroundings.active_attackers or any(
                u.kind in ("enemy", "patrol") and u.distance_hint != "far"
                for u in snap.surroundings.nearby_units
            ):
                return FieldAction("采集点有敌情")
            for node in o["nodes"]:
                if "harvested:" + node in hits or "node_empty:" + node in hits:
                    self.harvested[node] = snap.now
                    self.node_wait.pop(node, None)
                    if self.last_action == "gather:" + node:
                        self.attempts = 0
            dest = next(
                (
                    n
                    for n in o["nodes"]
                    if snap.now - self.harvested.get(n, -float("inf"))
                    >= o.get("respawn_s", 300)
                ),
                None,
            )
            if not dest:
                return FieldAction("等待采集点刷新")
            if "node:" + dest in hits:
                self.node_wait.pop(dest, None)
                action = FieldAction(
                    "gather:" + dest, click(hits["node:" + dest], "right")
                )
            elif "at:" + dest in hits:
                since = self.node_wait.setdefault(dest, snap.now)
                if snap.now - since >= 5:
                    self.harvested[dest] = snap.now
                    del self.node_wait[dest]
                return FieldAction("在采集点核对刷新状态")
            else:
                label, cmd = nav.travel(dest, snap, hits)
                action = FieldAction(label, cmd, travel=True)
        elif kind == "fish_cook":
            output = snap.quest_bag.items.get(o["output"])
            raw = snap.quest_bag.items.get(o["fish"])
            if output is None or raw is None:
                return FieldAction("核对生鱼与熟食库存")
            target = o.get("quantity", 1)
            if output >= target:
                self.advance()
                return FieldAction("已备齐熟食")
            fishing = raw < target - output
            dest = o["water"] if fishing else o["camp"]
            if "at:" + dest not in hits:
                label, cmd = nav.travel(dest, snap, hits)
                action = FieldAction(label, cmd, travel=True)
            elif fishing:
                if professions is None:
                    return FieldAction("等待读取钓鱼专业")
                if any(
                    u.kind in ("enemy", "patrol")
                    for u in snap.surroundings.nearby_units
                ):
                    return FieldAction("钓点有敌情")
                rod = (
                    professions.step_fishing(
                        snap, hits, frame_bgr=frame_bgr, prev_bgr=prev_bgr
                    )
                    if frame_bgr is not None
                    else professions.step_fishing(snap, hits)
                )
                if rod is None:
                    return FieldAction("等待可用鱼竿、抛竿按钮与水域")
                # Fishing can repeat successfully many times at the same spot.
                return FieldAction(rod.label, rod.command)
            elif "selected:" + o["recipe"] in hits and "create" in hits:
                action = FieldAction("cook:" + str(output), click(hits["create"]))
            else:
                cue = (
                    "recipe:" + o["recipe"] if "panel:craft" in hits else "open:cooking"
                )
                action = (
                    FieldAction(cue, click(hits[cue]))
                    if cue in hits
                    else FieldAction("等待烹饪配方")
                )
        else:
            action = self.party(o, snap, hits, nav)
        if (
            action.command
            and action.label == self.last_action
            and (self.attempts >= 3 or snap.now - self.last_sent < 1.5)
        ):
            return FieldAction("等待可见动作反馈 " + action.label)
        return action

    def party(self, o, snap, hits, nav):
        leader = o["leader"]
        if (
            o["kind"] == "instance"
            and self.seen_loading
            and "inside:" + o["id"] in hits
        ):
            self.advance()
            return FieldAction("已核对副本内部地标")
        if o["kind"] == "follow" and "done:" + o["id"] in hits:
            self.advance()
            return FieldAction("已到集合点")
        if snap.ui.screen_mode != "world" or "party:" + leader not in hits:
            return FieldAction("等待队伍成员身份")
        if o["kind"] == "instance":
            if self.entering and (self.seen_loading or snap.now - self.last_sent < 3):
                return FieldAction("等待进本载入与内部地标")
            entrance = o.get("entrance", o["id"])
            if "at:" + entrance not in hits:
                label, cmd = nav.travel(entrance, snap, hits)
                return FieldAction(label, cmd, travel=True)
            if "group_ready" in hits and "portal_centered" in hits:
                return FieldAction(
                    "enter_instance", Command(op="key_tap", key="W", hold_ms=450)
                )
            return FieldAction("等待队友集合与入口对齐")
        if "following:" + leader in hits or "in_range:" + leader in hits:
            self.attempts = 0
            return FieldAction("跟随中")
        if "follow:" + leader in hits:
            return FieldAction("follow:" + leader, click(hits["follow:" + leader]))
        if "party_menu:" + leader in hits:
            return FieldAction("等待跟随菜单项")
        return FieldAction(
            "party_menu:" + leader, click(hits["party:" + leader], "right")
        )

    def service(self, o, snap, hits, rows):
        kind, item, oid = o["kind"], o["item"], o["id"]
        panel, opener, selector, final = SERVICES[kind]
        receipt = "done:" + oid
        if receipt in hits:
            return FieldAction("等待上一条回执消失")
        enchant_target = o.get("enchant_target")
        if kind == "craft" and enchant_target and "enchant_cursor" in hits:
            point = hits.get("enchant_item:" + enchant_target)
            if point and "recipe_active:" + item in hits:
                return FieldAction("enchant:" + oid, click(point), receipt)
            return FieldAction("等候核对附魔光标与目标装备")
        if "panel:" + panel not in hits:
            tab = "tab:" + panel
            if tab in hits and (
                "panel:mailbox" in hits or "panel:auction_house" in hits
            ):
                return FieldAction(tab, click(hits[tab]))
            if snap.ui.screen_mode == "world" and opener in hits:
                return FieldAction(
                    "open:" + panel,
                    click(
                        hits[opener],
                        "right"
                        if opener in ("banker", "mailbox", "auctioneer", "trainer_npc")
                        else "left",
                    ),
                )
            return FieldAction("等待作业面板 " + panel)
        if kind in ("auction_sell", "mail_item", "bank_deposit") and (
            item in self.protected
            or item in snap.quest_bag.quest_items
            or "protected:" + item in hits
        ):
            return FieldAction("保留受保护物品")
        if kind in ("bank_deposit", "bank_withdraw") and selector + ":" + item in hits:
            return FieldAction(
                kind + ":" + oid, click(hits[selector + ":" + item], "right"), receipt
            )
        if (
            kind == "auction_sell"
            and "cursor_item:" + item in hits
            and "auction_slot" in hits
        ):
            return FieldAction("place_auction_item", click(hits["auction_slot"]))
        if kind == "mail_item" and "attached:" + item not in hits:
            slot = hits.get("bag_item:" + item)
            return (
                FieldAction("attach:" + item, click(slot, "right"))
                if slot
                else FieldAction("等待寄送物品")
            )
        selected = "selected:" + item in hits or rows.get("selected") == item
        if kind == "mail_item":
            selected = "attached:" + item in hits
        if kind == "mail_gold":
            selected = rows.get("recipient") == o["recipient"]
        if kind == "auction_buy" and not selected:
            selection = choose_listing(item, o["max_total"], hits, rows)
            if selection:
                return selection
        if not selected and kind != "mail_gold":
            selector += ":" + item
            if selector in hits:
                return FieldAction(selector, click(hits[selector]))
            return FieldAction("等待匹配的选择行")
        if kind in ("mail_gold", "mail_item"):
            recipient = o["recipient"]
            if rows.get("recipient") != recipient:
                contact = "contact:" + recipient
                return (
                    FieldAction(contact, click(hits[contact]))
                    if contact in hits
                    else FieldAction("核对收件人")
                )
            if "cod" in hits:
                return FieldAction("邮件含付款条件")
            if (
                kind == "mail_item"
                and "money_empty" not in hits
                and rows.get("total") != "0"
            ):
                return FieldAction("核对物品邮件未附金币")
            if kind == "mail_gold" and "attachment_empty" not in hits:
                return FieldAction("核对金币邮件无附件")
        if kind == "mail_receive" and ("cod" in hits or "free_mail" not in hits):
            return FieldAction("核对免费附件")
        if kind in ("auction_buy", "auction_sell", "mail_gold"):
            payment = check_payment(o, hits, rows)
            if payment:
                return payment
        if kind == "abandon" and "failed:" + item not in hits:
            return FieldAction("保留未失败任务")
        if kind == "auction_buy" and "confirm_buyout" not in hits:
            return (
                FieldAction("open_buyout", click(hits["buyout"]))
                if "buyout" in hits
                else FieldAction("等候一口价按钮")
            )
        if kind == "auction_buy":
            final = "confirm_buyout"
        if kind == "abandon" and final not in hits and "abandon" in hits:
            return FieldAction("open_abandon", click(hits["abandon"]))
        if "quantity" in o and rows.get("quantity") != str(o["quantity"]):
            return FieldAction("核对数量")
        if kind == "craft":
            qty = o.get("quantity", 1)
            if any(
                not isinstance(snap.quest_bag.items.get(mat), int)
                or snap.quest_bag.items[mat] < qty * count
                for mat, count in o.get("ingredients", {}).items()
            ):
                return FieldAction("等待备齐制作材料")
            if qty > 1:
                final = "create_batch"
            if enchant_target and final in hits:
                return FieldAction("start_enchant:" + item, click(hits[final]))
        if kind == "sort_bag" and o.get("slot"):
            final += ":" + o["slot"]
        if final not in hits:
            return FieldAction("等待最终操作控件")
        return FieldAction(kind + ":" + oid, click(hits[final]), receipt)


def choose_listing(item, max_total, hits, rows):
    # Select the cheapest eligible visible lot, comparing total buyout prices.
    eligible = []
    for key, value in rows.items():
        if not key.startswith("listing_name:") or value != item:
            continue
        row = key.split(":", 1)[1]
        total = money_in_copper(rows.get("listing_total:" + row, ""))
        if total is not None and 0 < total <= max_total and "listing:" + row in hits:
            eligible.append((total, row))
    if eligible:
        _, row = min(eligible)
        return FieldAction("listing:" + row, click(hits["listing:" + row]))
    if (
        "next_page" in hits
        and rows.get("page", "").isdigit()
        and any(k.startswith("listing_name:") for k in rows)
    ):
        return FieldAction("next_page:" + rows["page"], click(hits["next_page"]))
    return None


def fill_money_fields(wanted, hits, rows):
    for key, amount in (
        ("gold", wanted // 10000),
        ("silver", wanted // 100 % 100),
        ("copper", wanted % 100),
    ):
        value = rows.get(key, "")
        if not value and "empty:" + key not in hits:
            return FieldAction("核对金额栏 " + key)
        if (
            value.isascii()
            and value.isdigit()
            and int(value) == amount
            or not value
            and amount == 0
        ):
            continue
        if "focus:" + key not in hits:
            box = hits.get("input:" + key)
            return (
                FieldAction("focus:" + key, click(box))
                if box
                else FieldAction("等待金额输入框")
            )
        if value and not str(amount).startswith(value):
            if not value.isascii() or not value.isdigit():
                return FieldAction("等待清晰的金额文本")
            return FieldAction(
                "clear:" + key + value,
                Command(op="key_tap", key="BACKSPACE"),
            )
        digit = str(amount)[len(value)]
        return FieldAction("digit:" + key + value, Command(op="key_tap", key=digit))
    return FieldAction("等待总金额核对")


def check_payment(order, hits, rows):
    kind = order["kind"]

    def copper(key):
        return money_in_copper(rows.get(key, ""))

    total = copper("total")
    wanted = None
    if kind == "mail_gold":
        wanted = order["amount"]
    if kind == "auction_sell":
        samples = order.get("price_samples") or [
            price
            for k, v in rows.items()
            if k.startswith("market_price:")
            and (price := money_in_copper(v)) is not None
            and price > 0
        ]
        wanted = (
            max(order["min_total"], int(median(samples)) - 1)
            if samples
            else order["min_total"]
        )
        wanted = min(order.get("max_total", wanted), wanted)
    if wanted is not None and total != wanted:
        return fill_money_fields(wanted, hits, rows)
    if total is None or total <= 0:
        return FieldAction("等待总价读数")
    if kind == "auction_sell":
        if total < order["min_total"] or total > order.get("max_total", total):
            return FieldAction("上架总价超出范围")
        if order.get("reserve"):
            balance, deposit = copper("balance"), copper("fee")
            if (
                balance is None
                or deposit is None
                or balance - deposit < order["reserve"]
            ):
                return FieldAction("核对拍卖保管费与预留金币")
    else:
        balance = copper("balance")
        fee = copper("fee") if "fee" in rows else 0
        if (
            balance is None
            or fee is None
            or balance - total - fee < order.get("reserve", 0)
        ):
            return FieldAction("保留金币预算")
        if (
            kind == "mail_gold"
            and total != order["amount"]
            or kind == "auction_buy"
            and total > order["max_total"]
        ):
            return FieldAction("金额不符")
    return None


class OrderReader:
    """Cache unchanged OCR regions during browsing and reread money and identity before committing."""

    def __init__(self, regions, ocr):
        self.regions = {
            k[6:]: rect for k, rect in regions.items() if k.startswith("order:")
        }
        self.ocr = ocr
        self.cache = {}

    def read(self, image, *, verify=False):
        if self.ocr is None:
            return {}
        rows = {}
        for key, (x, y, w, h) in self.regions.items():
            crop = image[y : y + h, x : x + w]
            pixels = crop.tobytes()
            old = self.cache.get(key)
            if verify or old is None or pixels != old[0]:
                value = (
                    self.ocr.read_text(image, x, y, w, h).strip() if crop.size else ""
                )
                self.cache[key] = (pixels, value)
            rows[key] = self.cache[key][1]
        # On stock clients coin icons separate the three amounts.
        for prefix in {k[:-5] for k in rows if k.endswith(".gold")}:
            amounts = [
                rows.get(prefix + "." + unit, "")
                for unit in ("gold", "silver", "copper")
            ]
            if all(v.isascii() and v.isdigit() for v in amounts):
                gold, silver, copper = map(int, amounts)
                if silver < 100 and copper < 100:
                    rows[prefix] = str(gold * 10000 + silver * 100 + copper)
        return rows

    def unchanged(self, before, after):
        if before.shape != after.shape:
            return False
        return all(
            (before[y : y + h, x : x + w] == after[y : y + h, x : x + w]).all()
            for x, y, w, h in self.regions.values()
        )
