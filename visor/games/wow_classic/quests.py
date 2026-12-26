"""Section 3: Quest log parsing, all 8 Classic WoW quest archetypes, regional multi-quest
scheduling, reward selection, and strict non-abandonment / evidence-based progression.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from .state import QuestBagState, QuestEntry, QuestObjective, TargetState, WorldSnapshot

_DIRECTION_TOKENS = (
    "东北", "西北", "东南", "西南", "北边", "南边", "东边", "西边", "北方", "南方", "东方", "西方",
    "山上", "山后", "矿洞", "洞内", "营地", "河边", "桥", "旅店", "塔",
    "northeast", "northwest", "southeast", "southwest", "north", "south", "east", "west",
    "mine", "cave", "camp", "bridge", "inn", "tower",
)

_COUNT_RE = re.compile(r"([^\n:：]+?)\s*(?:[:：]\s*)?(\d+)\s*/\s*(\d+)")
_VERB_PREFIX_RE = re.compile(
    r"^(?:已消灭|消灭|击杀|杀死|猎杀|收集|取得|带回|拾取|打开|使用|kill|slay|collect|gather)\s+",
    flags=re.IGNORECASE,
)


def parse_quest_entry(
    title: str,
    body: str,
    *,
    giver: str | None = None,
    receiver: str | None = None,
    zone: str | None = None,
    quest_id: int | None = None,
    chain_stage: int = 1,
    objective_lines: list[str] | None = None,
) -> QuestEntry:
    """Parse raw OCR quest title, body, and objective lines into a structured `QuestEntry`."""
    norm_body = unicodedata.normalize("NFKC", body or "")
    low = norm_body.casefold()
    hints = [tok for tok in _DIRECTION_TOKENS if tok in low]

    lines = objective_lines if objective_lines is not None else [
        ln.strip() for ln in norm_body.splitlines() if ln.strip()
    ]
    objectives: list[QuestObjective] = []
    for ln in lines:
        m = _COUNT_RE.search(ln)
        if m:
            raw_label = m.group(1).strip(" -•·")
            label = _VERB_PREFIX_RE.sub("", raw_label).strip()
            # Also drop trailing "已消灭"/"slain" suffix when OCR puts it after the mob name
            label = re.sub(r"\s*(?:已消灭|已击杀|slain|killed)$", "", label, flags=re.IGNORECASE).strip() or raw_label
            cur, tot = int(m.group(2)), int(m.group(3))
            kind = _classify_objective_kind(label, norm_body)
            req_state = _infer_target_state_required(norm_body)
            objectives.append(
                QuestObjective(
                    kind=kind,
                    text=ln,
                    current=cur,
                    total=tot,
                    item_name=label if kind in ("collect_drop", "world_object", "use_item") else None,
                    target_names=[label] if kind in ("kill", "named_elite_drop", "use_item") else [],
                    target_state_required=req_state,
                    completed=(cur >= tot),
                )
            )

    if not objectives:
        kind = _classify_objective_kind(title, norm_body)
        req_state = _infer_target_state_required(norm_body)
        objectives.append(
            QuestObjective(
                kind=kind,
                text=(title or norm_body[:40]).strip(),
                current=0,
                total=1,
                target_state_required=req_state,
                completed=False,
            )
        )

    # Extract timed condition if mentioned
    timer_s: float | None = None
    tm = re.search(r"(\d+)\s*(?:分钟|min)", low)
    if tm and any(k in low for k in ("限时", "之内", "within", "minutes remaining")):
        timer_s = float(int(tm.group(1)) * 60)

    return QuestEntry(
        title=unicodedata.normalize("NFKC", title or "").strip(),
        text=norm_body,
        quest_id=quest_id,
        giver=giver,
        receiver=receiver or giver,
        zone=zone,
        direction_hints=hints,
        objectives=objectives,
        status="active",
        chain_stage=chain_stage,
        timer_remaining_s=timer_s,
    )


def _classify_objective_kind(label: str, full_text: str) -> str:
    txt = f"{label} {full_text}".casefold()
    if any(k in txt for k in ("护送", "保护", "防守", "escort", "protect", "defend")):
        return "escort_defend"
    if any(k in txt for k in ("使用", "对其使用", "捕网", "药水浇", "驯服", "虚弱", "use ", "weaken", "capture")):
        return "use_item"
    if any(k in txt for k in ("打开", "箱子", "采集", "地面", "木箱", "火盆", "矿石", "草药", "crate", "chest", "gather", "pick up")):
        return "world_object"
    if any(k in txt for k in ("探索", "发现", "进入", "到达", "触发", "explore", "discover", "investigate")):
        return "explore_event_timed"
    if any(k in txt for k in ("交谈", "对话", "送信", "转交", "报告", "带给", "talk to", "speak with", "deliver", "report to")):
        return "talk_deliver"
    if any(k in txt for k in ("精英", "首领", "头目", "悬赏", "通缉", "wanted", "elite", "head of", "头颅")):
        return "named_elite_drop"
    if any(k in txt for k in ("已消灭", "击杀", "杀死", "slain", "killed", "kill ")):
        return "kill"
    if any(k in txt for k in ("收集", "取得", "带回", "肉", "皮", "爪", "尾", "牙", "徽记", "徽章", "collect", "bring", "meat", "pelt", "tail")):
        return "collect_drop"
    return "kill"


def _infer_target_state_required(text: str) -> str:
    low = (text or "").casefold()
    if any(k in low for k in ("虚弱", "残血", "打残", "削弱", "weaken", "low health", "injured")):
        return "weakened"
    if any(k in low for k in ("尸体", "死后", "corpse", "dead")):
        return "dead"
    if any(k in low for k in ("活体", "活着", "alive", "living")):
        return "alive"
    return "any"


def match_target_to_objective(
    target: TargetState,
    objective: QuestObjective,
    *,
    researched_sources: set[str] | None = None,
) -> tuple[bool | None, str]:
    """Section 3 & 4.3: Verify whether the currently targeted unit satisfies `objective`.

    Strictly distinguishes exact suffixes (e.g. `狗头人斥候` != `狗头人矿工`) and separates
    mob-type recognition from drop confirmation. Returns `(True|False|None, reason)`.
    """
    if not target.name:
        return None, "target_name_unknown"
    tname = unicodedata.normalize("NFKC", target.name).strip()
    if target.tapped_by_other is True:
        return False, "tapped_by_other_player"

    candidates = {unicodedata.normalize("NFKC", n).strip() for n in objective.target_names if n}
    if researched_sources:
        candidates |= {unicodedata.normalize("NFKC", n).strip() for n in researched_sources if n}

    if not candidates:
        return None, "no_verified_target_names_yet"

    # Exact match first (prevents same-family suffix mismatch!)
    if tname in candidates:
        if objective.kind == "collect_drop":
            return True, "matched_drop_source_await_loot_verify"
        return True, "exact_name_match"

    # Reject same-family different-suffix targets explicitly
    for cand in candidates:
        if len(cand) >= 2 and (tname.startswith(cand[:2]) or cand.startswith(tname[:2])) and tname != cand:
            return False, f"same_family_suffix_mismatch:{tname}!={cand}"
    return False, f"name_not_in_objective:{tname}"


@dataclass(frozen=True)
class QuestStepPlan:
    action: str  # kill_target|collect_from_mob|interact_world_object|use_quest_item|talk_or_deliver|explore_location|escort_protect|defer_elite|turn_in|accept_quest|check_bag_or_source|choose_reward|open_quest_log|done
    quest_title: str
    objective_kind: str
    reason: str
    stop_auto_attack: bool = False
    recall_pet: bool = False
    do_not_chase_far: bool = False
    wait_cast_complete: bool = False
    recommended_reward_index: int | None = None


class QuestManager:
    """Section 3 multi-quest scheduler, 8-type objective execution planner & reward selector."""

    def __init__(self, *, empty_drop_diag_threshold: int = 6) -> None:
        self.empty_drop_diag_threshold = max(2, int(empty_drop_diag_threshold))
        self.retry_after: dict[str,float] = {}
        self.abandoned_count: int = 0  # Guard invariant: MUST stay 0 (never auto-abandon!)

    def select_reward(
        self,
        rewards: list[dict[str, Any]],
        *,
        class_name: str,
        bag_free_slots: int | None,
    ) -> tuple[int | None, str]:
        """Choose quest reward checking bag space, class usability, upgrade score, and vendor value."""
        if not rewards:
            return None, "no_rewards"
        if bag_free_slots is not None and bag_free_slots < 1:
            return None, "bag_full_make_space_before_turnin"

        best_idx = 0
        best_score = -1e9
        cls = (class_name or "unknown").casefold()
        for idx, rw in enumerate(rewards):
            allowed = [str(c).casefold() for c in rw.get("allowed_classes", [])]
            usable = (not allowed) or (cls in allowed)
            upgrade = float(rw.get("upgrade_score", 0.0)) if usable else 0.0
            vendor = float(rw.get("vendor_copper", 0.0))
            score = (1000.0 + upgrade * 100.0 if usable and upgrade > 0 else 0.0) + vendor * 0.01
            if score > best_score:
                best_score = score
                best_idx = idx
        return best_idx, f"selected_reward_idx={best_idx}"

    def is_elite_beyond_solo(self, target: TargetState, player_level: int | None) -> bool:
        """Section 3.8: Defer named/elite targets clearly beyond solo capability."""
        if target.level == "boss_skull":
            return True
        if target.classification in ("elite", "rare_elite", "boss"):
            if isinstance(target.level, int) and player_level is not None:
                return target.level >= player_level - 1
            return True
        return bool(
            isinstance(target.level, int)
            and player_level is not None
            and target.level >= player_level + 4
        )

    def schedule_next_quest(self, snap: WorldSnapshot) -> QuestEntry | None:
        """Batch same-zone quests; prioritize ready turn-ins (if bag space allows), timed quests,
        same-zone active objectives, then lowest remaining work. Never auto-abandons quests.
        """
        qb: QuestBagState = snap.quest_bag
        candidates = [q for q in qb.quests if q.status in ("active", "ready_to_turn_in")]
        available=[q for q in candidates if self.retry_after.get(q.title,0)<=snap.now]
        candidates=available or candidates
        if not candidates:
            return next((q for q in qb.quests if q.status=="failed"),None)

        cur_zone = (snap.ui.zone_name or "").casefold()

        def sort_key(q: QuestEntry) -> tuple[int, int, float, int]:
            done = q.all_objectives_done() is True
            same_zone = 0 if (cur_zone and q.zone and q.zone.casefold() == cur_zone) else 1
            # Timed quests get highest priority if feasible
            timed_prio = 0 if (q.timer_remaining_s is not None and q.timer_remaining_s > 0) else 1
            if done:
                # Ready to turn in in same zone comes first unless bag is confirmed full
                bag_ok = not (q.rewards and qb.bag_free_slots == 0)
                return (0 if (same_zone == 0 and bag_ok) else 2, timed_prio, 0.0, 0)
            rem = sum(
                max(0, (o.total or 1) - (o.current or 0))
                for o in q.objectives
                if o.is_done() is not True
            )
            return (1, timed_prio, float(same_zone), rem)

        candidates.sort(key=sort_key)
        return candidates[0]

    def plan_step(
        self,
        snap: WorldSnapshot,
        *,
        researched_sources: set[str] | None = None,
        escort_npc_alive: bool | None = None,
        escort_npc_moving: bool | None = None,
    ) -> QuestStepPlan:
        """Derive the concrete next quest action across all 8 Classic quest archetypes."""
        qb = snap.quest_bag
        if not qb.quests:
            if not qb.quest_log_opened:
                return QuestStepPlan("open_quest_log", "", "unknown", "任务列表未知，先打开任务日志读取")
            return QuestStepPlan("done", "", "none", "当前无未完成任务")

        quest = self.schedule_next_quest(snap)
        if quest is None:
            return QuestStepPlan("done", "", "none", "所有可做任务已完成或暂缓")

        # Check completion & reward selection
        if quest.all_objectives_done() is True:
            if quest.rewards:
                ridx, rreason = self.select_reward(
                    quest.rewards,
                    class_name=snap.self_state.class_name,
                    bag_free_slots=qb.bag_free_slots,
                )
                if ridx is None:
                    return QuestStepPlan("check_bag_or_source", quest.title, "turn_in", rreason)
                return QuestStepPlan(
                    "choose_reward", quest.title, "turn_in",
                    f"前往交付人 {quest.receiver or '未知'} 并选择奖励 #{ridx}",
                    recommended_reward_index=ridx,
                )
            return QuestStepPlan("turn_in", quest.title, "turn_in", f"目标已完成，前往交付给 {quest.receiver or '交付人'}")

        if not quest.objectives:
            return QuestStepPlan("open_quest_log", quest.title, "unknown", "重新读取缺失的任务目标")

        # Pick first unfinished objective
        obj = next((o for o in quest.objectives if o.is_done() is not True), quest.objectives[0])

        # Archetype 7: Escort / Defend
        if obj.kind == "escort_defend":
            if escort_npc_alive is False or quest.status == "failed":
                return QuestStepPlan("accept_quest", quest.title, obj.kind, "护送目标阵亡或任务失败，检查能否重新接取")
            return QuestStepPlan(
                "escort_protect", quest.title, obj.kind,
                "跟随护送NPC节奏并清理波次敌人，绝不追怪远离保护对象",
                do_not_chase_far=True,
            )

        # Archetype 4: Use quest item on unit / location
        if obj.kind == "use_item":
            need_weak = obj.target_state_required == "weakened"
            tgt_weak_now = (
                need_weak
                and snap.target.hp_pct is not None
                and snap.target.hp_pct <= 35.0
                and snap.target.alive is True
            )
            return QuestStepPlan(
                "use_quest_item", quest.title, obj.kind,
                "调整距离并对满足条件的目标使用任务物品（虚弱要求时立即停普攻并召回宠物）",
                stop_auto_attack=bool(tgt_weak_now or need_weak and snap.target.hp_pct is not None and snap.target.hp_pct <= 40.0),
                recall_pet=bool(tgt_weak_now),
                wait_cast_complete=True,
            )

        # Archetype 3: World object / chest / ground pickup
        if obj.kind == "world_object":
            if quest.requires_key and qb.items.get(quest.requires_key) == 0:
                return QuestStepPlan("check_bag_or_source", quest.title, obj.kind, f"缺少前置钥匙/道具：{quest.requires_key}")
            return QuestStepPlan(
                "interact_world_object", quest.title, obj.kind,
                "清完周边威胁后靠近地面物件并等待读条/交互完成",
                wait_cast_complete=True,
            )

        # Archetype 5: Talk / Deliver / Multi-stage dialog
        if obj.kind == "talk_deliver":
            if quest.requires_item and qb.items.get(quest.requires_item) == 0:
                return QuestStepPlan("check_bag_or_source", quest.title, obj.kind, f"缺少送信/交付物：{quest.requires_item}")
            return QuestStepPlan("talk_or_deliver", quest.title, obj.kind, f"核对NPC {quest.receiver or ''} 并选择对应对话分支，留意后续任务")

        # Archetype 6: Explore / Event / Timed errand
        if obj.kind == "explore_event_timed":
            if quest.timer_remaining_s is not None and quest.timer_remaining_s <= 0.0:
                return QuestStepPlan("accept_quest", quest.title, obj.kind, "限时任务已超时，返回接取人检查能否重接")
            return QuestStepPlan("explore_location", quest.title, obj.kind, "按地标与方向线索前往子区域/入口，以探索完成或事件更新为准")

        # Archetype 8: Named / Elite target
        if obj.kind == "named_elite_drop":
            if self.is_elite_beyond_solo(snap.target, snap.self_state.level):
                quest.status = "deferred"
                quest.deferred_reason = f"target_beyond_solo:{snap.target.name}:{snap.target.classification}"
                return QuestStepPlan("defer_elite", quest.title, obj.kind, "目标明显超出单人能力，暂缓并转做其他任务")
            return QuestStepPlan("kill_target", quest.title, obj.kind, "核对命名怪身份与归属后安全拉怪击杀并搜尸")

        # Archetype 2: Collect drop from mobs
        if obj.kind == "collect_drop":
            no_drop_kills = obj.kills_observed - obj.drops_observed
            if no_drop_kills >= self.empty_drop_diag_threshold and obj.drops_observed == 0:
                return QuestStepPlan(
                    "check_bag_or_source", quest.title, obj.kind,
                    f"连续 {no_drop_kills} 次击杀无掉落，复核怪种、所在区域、拾取资格与背包空间",
                )
            if qb.bag_free_slots == 0:
                return QuestStepPlan("check_bag_or_source", quest.title, obj.kind, "背包已满，无法拾取任务掉落")
            return QuestStepPlan("collect_from_mob", quest.title, obj.kind, "击杀匹配来源怪并搜尸核对背包与任务计数（允许单次空掉落）")

        # Archetype 1: Kill mob(s)
        matched, mreason = match_target_to_objective(snap.target, obj, researched_sources=researched_sources)
        return QuestStepPlan(
            "kill_target", quest.title, "kill",
            f"优先选择安全未完成目标（当前目标匹配：{matched} / {mreason}）",
        )
