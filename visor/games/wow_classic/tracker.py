"""Visible quest tracker rows and action-bar/inventory readings from calibrated ROIs."""

import re
from collections import defaultdict

from .quests import parse_quest_entry
from .state import QuestObjective


def read_field_rows(image, regions, ocr):
    """Refresh one batch atomically. A missing OCR line stays unknown."""
    if ocr is None:
        return {}
    rows = {}
    for key, rect in regions.items():
        if key.startswith(
            ("title:", "objective:", "count:", "price:", "timer:", "stat:", "talent:", "profession:", "gear:", "worn:")
        ) or key in (
            "quest_text",
            "character_level",
            "copper",
            "free_slots",
            "stance_name",
            "engaged_count",
            "weapon_skill",
            "combo_points",
            "soul_shards",
            "offer_title",
            "durability_pct",
        ):
            text = ocr.read_text(image, *rect).strip()
            if text:
                rows[key] = text
    return rows


def tracker_entries(rows, hits=(), regions=()):
    groups = defaultdict(list)
    for key, value in rows.items():
        if key.startswith("objective:"):
            _, group, order = key.split(":", 2)
            groups[group].append((int(order), value))
    quests = []
    for key, title in rows.items():
        if key.startswith("title:"):
            group = key.split(":", 1)[1]
            lines = [value for _, value in sorted(groups[group])]
            if lines:
                quest = parse_quest_entry(
                    title, "\n".join(lines), objective_lines=lines
                )
                if "daily:" + title in hits or re.search(r"\[(?:daily|日常)\]|【日常】", title, re.IGNORECASE):
                    quest.recurrence = "daily"
                elif "weekly:" + title in hits or re.search(r"\[(?:weekly|周常)\]|【周常】", title, re.IGNORECASE):
                    quest.recurrence = "weekly"
                quest.objectives = []
                for line in lines:
                    part = parse_quest_entry(line, line, objective_lines=[line])
                    quest.objectives.extend(part.objectives)
                if any(
                    k.startswith(f"objective:{group}:") and k not in rows
                    for k in regions
                ):
                    quest.objectives.append(
                        QuestObjective(kind="unknown", text="待核对目标行")
                    )
                timer = re.fullmatch(
                    r"(\d{1,3}):([0-5]\d)", rows.get("timer:" + group, "")
                )
                if timer:
                    quest.timer_remaining_s = int(timer[1]) * 60 + int(timer[2])
                if "failed:" + title in hits or quest.timer_remaining_s == 0:
                    quest.status = "failed"
                elif "completed:" + title in hits:
                    quest.status = "ready_to_turn_in"
                quests.append(quest)
    if not quests and rows.get("quest_text"):
        text = rows["quest_text"]
        quests.append(parse_quest_entry(text.splitlines()[0], text))
    return quests


def query_for(quest):
    """Use a progress-independent key. Different objectives are researched separately."""
    if quest is None:
        return ""
    objective = next(
        (obj for obj in quest.objectives if obj.is_done() is not True), None
    )
    if quest.all_objectives_done() is True or quest.status == "failed":
        return quest.title + (
            "\n交付地点" if quest.status != "failed" else "\n重新接取地点"
        )
    if objective is None or objective.text == "待核对目标行":
        return ""
    clean = lambda s: re.sub(r"\d+\s*/\s*\d+", "", s).strip()
    return clean(quest.title) + "\n" + clean(objective.text)


def apply_notes(quest, result):
    if not quest or not result:
        return
    quest.giver = result.get("giver") or quest.giver
    quest.receiver = result.get("receiver") or quest.receiver
    for name in result.get("landmarks", []):
        if name not in quest.direction_hints:
            quest.direction_hints.insert(0, name)
    obj = next((o for o in quest.objectives if o.is_done() is not True), None)
    if obj is None:
        return
    kind = result.get("quest_kind")
    if kind in {
        "use_item",
        "explore_event_timed",
        "escort_defend",
        "collect_drop",
        "talk_deliver",
        "world_object",
        "named_elite_drop",
        "kill",
    }:
        obj.kind = kind
    notes = result.get("notes", "").casefold()
    if obj.kind == "use_item" and any(w in notes for w in ("虚弱", "削弱", "weaken")):
        obj.target_state_required = "weakened"
    required = result.get("target_state")
    if obj.kind == "use_item" and required in ("alive", "dead", "weakened", "location"):
        obj.target_state_required = required


def apply_readings(snap, rows):
    if "offer_title" in rows:
        snap.client_meta["offer_title"] = rows["offer_title"]
    for key, text in rows.items():
        if not re.fullmatch(r"\d{1,8}", text):
            continue
        value = int(text)
        if key == "durability_pct" and value <= 100 or key.startswith(("stat:", "profession:", "talent:", "gear:", "worn:")):
            snap.client_meta[key] = value
        elif key == "free_slots":
            snap.quest_bag.bag_free_slots = value
        elif key == "copper":
            snap.quest_bag.gold_copper = value
        elif key == "character_level" and 1 <= value <= 60:
            snap.self_state.level = value
        elif key == "engaged_count":
            snap.client_meta[key] = value
        elif key == "weapon_skill":
            snap.capabilities.weapon_skill = value
        elif key in ("combo_points", "soul_shards"):
            setattr(snap.self_state, key, value)
        elif key.startswith("count:"):
            item = key.split(":", 1)[1]
            snap.quest_bag.items[item] = value
            if item in snap.capabilities.consumables:
                snap.capabilities.consumables[item] = value
            if item == "ammo":
                snap.self_state.ammo_count = value
        elif key.startswith("price:"):
            snap.client_meta[key] = value
    if rows.get("stance_name"):
        snap.self_state.stance_or_form = rows["stance_name"]
