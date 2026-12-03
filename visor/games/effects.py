"""Game-agnostic causal object/patch effect learner (`contact -> state delta -> valence`).

Instead of hardcoding which visual objects or entity tags are "good" (e.g. nitro,
health orbs, loot shrines) or "bad" (e.g. bananas, fire pools, AoE traps), this
Layer-1 module observes what actually happens to measurable agent state shortly
after touching or passing over an object/patch:

  - Resource/HP/score gain or clean speed boost -> positive valence (+, seek)
  - Unexpected slowdown/spin while accelerating, HP loss, or forced reset -> negative valence (-, avoid)
  - Repeated contact with no state change -> neutral (0, ignore)

Each belief stores both supporting evidence and counter-examples so if a visual
appearance changes meaning in a different scene/map, contradictory outcomes
automatically narrow confidence or retract the rule.
"""

from __future__ import annotations

import math
from collections import deque
from statistics import median
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import cv2
import numpy as np

from ..atomic import atomic_write_json, file_lock, load_json_tolerant


def visual_signature(patch_bgr: np.ndarray, *, shape_tag: str = "") -> str:
    """Build a compact, lighting-tolerant visual prototype key from any BGR image patch.

    Works with zero game metadata (pure pixels): quantizes median HSV of the patch's
    central region plus coarse aspect ratio so recurring pickups/hazards cluster into
    reusable keys like `vis:h024_s180_v180_sq`.
    """
    if patch_bgr is None or patch_bgr.size == 0:
        return "vis:empty"
    h, w = patch_bgr.shape[:2]
    y0, y1 = max(0, h // 5), max(1, h - h // 5)
    x0, x1 = max(0, w // 5), max(1, w - w // 5)
    core = patch_bgr[y0:y1, x0:x1]
    if core.size == 0:
        core = patch_bgr
    hsv = cv2.cvtColor(core, cv2.COLOR_BGR2HSV)
    med_h = int(round(float(np.median(hsv[:, :, 0])) / 12.0) * 12) % 180
    med_s = int(round(float(np.median(hsv[:, :, 1])) / 45.0) * 45)
    med_v = int(round(float(np.median(hsv[:, :, 2])) / 45.0) * 45)
    if not shape_tag:
        aspect = w / max(1.0, float(h))
        shape_tag = "wide" if aspect > 1.45 else ("tall" if aspect < 0.68 else "sq")
    return f"vis:h{med_h:03d}_s{med_s:03d}_v{med_v:03d}_{shape_tag}"


def default_effect_scorer(
    before: Mapping[str, float],
    after: Mapping[str, float],
    intent: Mapping[str, Any] | None = None,
) -> tuple[float, dict[str, float]]:
    """Universal causal reward scorer mapping `(state_before, state_after)` to `[-1, +1]`.

    Supports standard cross-game numeric state keys (all optional):
      - `resource` / `nitro` / `mana`: resource bar in `[0, 1]` (+gain = positive)
      - `hp`: health fraction in `[0, 1]` (+gain = positive, -loss = negative)
      - `score` / `loot`: monotonic counter (+gain = positive)
      - `speed`: movement speed (unexpected drop while accelerating = negative; boost = positive)
      - `yaw_abs` / `spin_deg`: sudden uncommanded heading disruption = negative
      - `rescued` / `died`: discrete failure flag (>0 = strong negative)
    """
    intent = intent or {}
    deltas: dict[str, float] = {}
    score = 0.0

    # 1. Explicit failure flags (death / rescue / forced reset)
    if float(after.get("died", 0.0)) > float(before.get("died", 0.0)) or float(after.get("rescued", 0.0)) > float(before.get("rescued", 0.0)):
        deltas["failure"] = 1.0
        return -1.0, deltas

    # 2. Resource / nitro / mana pickup
    for rkey in ("resource", "nitro", "mana"):
        if rkey in before and rkey in after:
            dr = float(after[rkey]) - float(before[rkey])
            deltas[f"d_{rkey}"] = round(dr, 4)
            # Ignore deliberate spending (e.g. player holding boost/cast key)
            spending = bool(intent.get("spending_resource", False))
            if dr >= 0.03:
                # Scale smoothly: small pickup (+0.06 -> +0.55), big pickup (+0.18 -> +1.0)
                score += min(1.0, 0.35 + dr * 3.8)
            elif dr <= -0.08 and not spending:
                score -= min(0.85, abs(dr) * 3.0)

    # 3. Health / shield change (ARPG / MMO / action)
    if "hp" in before and "hp" in after:
        dhp = float(after["hp"]) - float(before["hp"])
        deltas["d_hp"] = round(dhp, 4)
        if dhp >= 0.04:
            score += min(1.0, 0.40 + dhp * 3.0)
        elif dhp <= -0.04:
            score -= min(1.0, 0.45 + abs(dhp) * 3.5)

    # 4. Score / loot / XP counter
    for skey in ("score", "loot", "xp"):
        if skey in before and skey in after:
            ds = float(after[skey]) - float(before[skey])
            if ds > 0.0:
                deltas[f"d_{skey}"] = round(ds, 3)
                score += min(0.90, 0.50 + 0.10 * math.log1p(ds))

    # 5. Speed / motion disruption vs clean boost (racing & movement games)
    if "speed" in before and "speed" in after:
        v0 = float(before["speed"])
        v1 = float(after["speed"])
        dv = v1 - v0
        deltas["d_speed"] = round(dv, 3)
        accelerating = bool(intent.get("accelerating", True))
        braking = bool(intent.get("braking", False))
        boosting = bool(intent.get("boosting", False))
        off_road = bool(intent.get("off_road", False))
        if accelerating and not braking and not off_road and v0 >= 2.8 and dv <= -1.35:
            score -= min(1.0, 0.45 + (abs(dv) - 1.35) * 0.30)
        elif dv >= 1.45 and not boosting and not off_road and v0 >= 1.5:
            score += min(0.85, 0.40 + (dv - 1.45) * 0.25)

    # 6. Sudden uncommanded spin / heading knockback
    if "yaw_abs" in before and "yaw_abs" in after:
        dyaw = float(after["yaw_abs"]) - float(before["yaw_abs"])
        deltas["d_yaw_abs"] = round(dyaw, 2)
        if dyaw >= 22.0 and not bool(intent.get("sharp_corner", False)):
            score -= min(0.85, 0.40 + (dyaw - 22.0) * 0.02)

    return float(np.clip(score, -1.0, 1.0)), deltas


@dataclass
class _PendingContact:
    key: str
    contact_t: float
    due_t: float
    state_before: dict[str, float]
    intent: dict[str, Any]
    context: str
    visual_key: str | None = None
    meta: dict[str, Any] | None = None


class MatchedOutcomeBaseline:
    """Estimate ordinary state changes from non-overlapping, event-free windows."""

    def __init__(self, fields: tuple[str, ...], horizon: float):
        self.fields = fields
        self.horizon = horizon
        self.samples = {}
        self.window = None

    def observe(self, now, state, group, *, clear, stratum=None):
        if not clear:
            self.window = None
            return
        if self.window is not None:
            start, previous_group, initial_stratum, before = self.window
            elapsed = now - start
            if previous_group == group and 0 <= elapsed < self.horizon:
                return
            if previous_group == group and self.horizon <= elapsed <= self.horizon * 1.25:
                values = tuple((state[k] - before[k]) * self.horizon / elapsed for k in self.fields)
                self.samples.setdefault((group, initial_stratum), deque(maxlen=32)).append(values)
        self.window = (now, group, stratum, dict(state))

    def expected(self, group, stratum=None):
        rows = self.samples.get((group, stratum), ())
        if len(rows) < 3:
            return {}
        return dict(zip(self.fields, map(median, zip(*rows))))

    def variation(self, group, stratum=None):
        rows = self.samples.get((group, stratum), ())
        if len(rows) < 3:
            return {}
        spread = {}
        for key, column in zip(self.fields, zip(*rows)):
            centre = median(column)
            spread[key] = median(abs(v - centre) for v in column)
        return spread


class ObjectEffectLearner:
    """Learn positive/negative/neutral valences of game objects purely from post-contact effects.

    Persists across scenes/tracks in `object_effects.json` with evidence counts,
    mean observed state deltas, context scopes, and counter-example tracking.
    """

    MAX_HISTORY: int = 32

    def __init__(
        self,
        path: Path | None = None,
        *,
        scorer: Callable[[Mapping[str, float], Mapping[str, float], Mapping[str, Any] | None], tuple[float, dict[str, float]]] = default_effect_scorer,
        prior_strength: float = 1.0,
        positive_threshold: float = 0.28,
        negative_threshold: float = -0.28,
    ) -> None:
        self.path = Path(path) if path is not None else None
        self._scorer = scorer
        self.prior_strength = max(0.25, float(prior_strength))
        self.positive_threshold = float(positive_threshold)
        self.negative_threshold = float(negative_threshold)

        self.entries: dict[str, dict[str, Any]] = {}
        self._pending: list[_PendingContact] = []
        self._recent_contacts: dict[str, float] = {}
        self._pending_updates: list[tuple[str, float, dict[str, float], str, str | None]] = []
        self.load()

    def load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        raw = load_json_tolerant(self.path, {}) or {}
        if isinstance(raw, dict) and isinstance(raw.get("entries"), dict):
            self.entries = {str(k): dict(v) for k, v in raw["entries"].items() if isinstance(v, dict)}

    def reset_episode(self) -> None:
        self._pending.clear()
        self._recent_contacts.clear()
        self._pending_updates.clear()

    def interrupt(self) -> None:
        """Discard in-flight contacts across teleports, pauses, or scene loads."""
        self._pending.clear()

    def _ensure_entry(self, key: str) -> dict[str, Any]:
        slot = self.entries.get(key)
        if slot is None:
            slot = {
                "pos": 0,
                "neg": 0,
                "neutral": 0,
                "score_sum": 0.0,
                "count": 0,
                "contexts": {},
                "visual_keys": [],
                "mean_effects": {},
                "counter_examples": 0,
                "recent_scores": [],
            }
            self.entries[key] = slot
        return slot

    def observe_contact(
        self,
        *,
        now: float,
        key: str,
        state_before: Mapping[str, float],
        wait_s: float = 0.55,
        intent: Mapping[str, Any] | None = None,
        context: str = "",
        visual_key: str | None = None,
        cooldown_s: float = 1.2,
        meta: dict[str, Any] | None = None,
    ) -> bool:
        """Register touching/passing over an object to measure its causal effect after `wait_s`."""
        k = str(key).strip()
        if not k:
            return False
        t = float(now)
        last_t = self._recent_contacts.get(k, -1e9)
        if (t - last_t) < max(0.1, float(cooldown_s)):
            return False
        self._recent_contacts[k] = t
        if meta and "comparison_fields" in meta:
            for pending in self._pending:
                if (pending.due_t >= t and pending.key != k and pending.meta
                        and "comparison_fields" in pending.meta):
                    pending.meta["overlap"] = True
                    meta = {**meta, "overlap": True}
        if len(self._pending) >= 24:
            self._pending.pop(0)
        self._pending.append(
            _PendingContact(
                key=k,
                contact_t=t,
                due_t=t + max(0.08, float(wait_s)),
                state_before={str(sk): float(sv) for sk, sv in state_before.items() if isinstance(sv, (int, float)) and math.isfinite(sv)},
                intent=dict(intent) if intent else {},
                context=str(context or ""),
                visual_key=str(visual_key) if visual_key else None,
                meta=dict(meta) if meta else None,
            )
        )
        return True

    def record_pickup(self, key: str, resource_gain: float, context: str) -> None:
        """Store a pickup supported by an independent visual encounter verifier."""
        reward, deltas = self._scorer({"resource": 0.0}, {"resource": resource_gain}, {})
        if reward > 0:
            self._apply_observation(self._ensure_entry(key), reward, deltas, context, None)
            self._pending_updates.append((key, reward, deltas, context, None))

    def _apply_observation(
        self,
        entry: dict[str, Any],
        reward: float,
        deltas: Mapping[str, float],
        context: str,
        visual_key: str | None,
    ) -> None:
        prev_val = self._compute_valence(entry)
        entry["count"] = int(entry.get("count", 0)) + 1
        entry["score_sum"] = round(float(entry.get("score_sum", 0.0)) + float(reward), 4)
        if reward >= 0.22:
            entry["pos"] = int(entry.get("pos", 0)) + 1
            if prev_val <= self.negative_threshold:
                entry["counter_examples"] = int(entry.get("counter_examples", 0)) + 1
        elif reward <= -0.22:
            entry["neg"] = int(entry.get("neg", 0)) + 1
            if prev_val >= self.positive_threshold:
                entry["counter_examples"] = int(entry.get("counter_examples", 0)) + 1
        else:
            entry["neutral"] = int(entry.get("neutral", 0)) + 1

        recent = list(entry.get("recent_scores", []))
        recent.append(round(float(reward), 3))
        del recent[:-self.MAX_HISTORY]
        entry["recent_scores"] = recent

        # Update running mean effect per numeric delta key
        n = max(1, int(entry["count"]))
        me = dict(entry.get("mean_effects", {}))
        for dk, dv in deltas.items():
            prev_m = float(me.get(dk, 0.0))
            me[dk] = round(prev_m + (float(dv) - prev_m) / n, 4)
        entry["mean_effects"] = me

        if context:
            ctxs = dict(entry.get("contexts", {}))
            cslot = dict(ctxs.get(context, {"count": 0, "score_sum": 0.0}))
            cslot["count"] = int(cslot["count"]) + 1
            cslot["score_sum"] = round(float(cslot["score_sum"]) + float(reward), 4)
            ctxs[context] = cslot
            entry["contexts"] = ctxs

        if visual_key:
            vkeys = list(entry.get("visual_keys", []))
            if visual_key not in vkeys:
                vkeys.append(visual_key)
                del vkeys[:-8]
            entry["visual_keys"] = vkeys

    def update(self, now: float, state_now: Mapping[str, float], *, valid: bool = True,
               action_context=None) -> list[dict[str, Any]]:
        """Settle due contacts, attribute observed state deltas, and return settled event records."""
        if not self._pending:
            return []
        if not valid:
            self.interrupt()
            return []
        t = float(now)
        cur_state = {str(sk): float(sv) for sk, sv in state_now.items() if isinstance(sv, (int, float)) and math.isfinite(sv)}
        still_pending: list[_PendingContact] = []
        settled: list[dict[str, Any]] = []
        for item in self._pending:
            meta = item.meta or {}
            if "action_context" in meta and action_context != meta["action_context"]:
                meta["action_changed"] = True
            if t < item.due_t:
                still_pending.append(item)
                continue
            after = cur_state.copy()
            if "comparison_fields" in meta:
                if meta.get("overlap") or t - item.due_t > 0.25 * (item.due_t - item.contact_t):
                    continue
                expected = meta["expected_delta"]
                for field in meta["comparison_fields"]:
                    if field not in expected or meta.get("action_changed"):
                        after.pop(field, None)
                    elif field in after:
                        after[field] -= expected[field]
                        noise = meta.get("variation", {}).get(field, 0.0)
                        residual = after[field] - item.state_before[field]
                        after[field] -= math.copysign(min(abs(residual), noise), residual)
                if meta.get("action_changed"):
                    for field in ("resource", "mana", "nitro"):
                        if field in after and field in item.state_before and after[field] < item.state_before[field]:
                            after.pop(field)
            reward, deltas = self._scorer(item.state_before, after, item.intent)
            # Unconfirmed proximity with neither a measured effect nor a matching
            # comparison is missing evidence, not a neutral observation.
            if "comparison_fields" in meta and not reward and (
                meta.get("action_changed") or not meta["expected_delta"]
            ):
                continue
            entry = self._ensure_entry(item.key)
            self._apply_observation(entry, reward, deltas, item.context, item.visual_key)
            self._pending_updates.append((item.key, reward, deltas, item.context, item.visual_key))
            # Also mirror observation onto the linked visual prototype key so pure-vision lookup learns too!
            if item.visual_key and item.visual_key != item.key:
                ventry = self._ensure_entry(item.visual_key)
                self._apply_observation(ventry, reward, deltas, item.context, None)
                self._pending_updates.append((item.visual_key, reward, deltas, item.context, None))
            settled.append({
                "key": item.key,
                "visual_key": item.visual_key,
                "context": item.context,
                "contact_t": round(item.contact_t, 3),
                "settled_t": round(t, 3),
                "reward": round(reward, 3),
                "deltas": deltas,
                "valence": round(self.valence(item.key, context=item.context), 3),
                "classification": self.classify(item.key, context=item.context),
            })
        self._pending = still_pending
        return settled

    def _compute_valence(self, entry: Mapping[str, Any], *, context: str = "") -> float:
        # Prefer context-specific evidence when sufficient context samples exist (handles
        # appearance meaning shifts across maps/zones, e.g. blue snow vs blue water).
        if context and isinstance(entry.get("contexts"), Mapping):
            cslot = entry["contexts"].get(context)
            if isinstance(cslot, Mapping) and int(cslot.get("count", 0)) >= 2:
                cc = int(cslot["count"])
                return float(np.clip(float(cslot["score_sum"]) / (cc + self.prior_strength), -1.0, 1.0))

        # Use recent window when counter-examples exist so retracted/shifted rules adapt fast!
        recent = entry.get("recent_scores")
        if isinstance(recent, list) and recent:
            tail = recent[-8:]
            val = sum(float(x) for x in tail) / (len(tail) + self.prior_strength)
            # Penalize conflicting evidence (both positive and negative outcomes on same key)
            pos_n = sum(1 for x in tail if float(x) >= 0.22)
            neg_n = sum(1 for x in tail if float(x) <= -0.22)
            if pos_n > 0 and neg_n > 0:
                conflict_ratio = min(pos_n, neg_n) / max(1, pos_n + neg_n)
                val *= max(0.0, 1.0 - 2.0 * conflict_ratio)
            return float(np.clip(val, -1.0, 1.0))

        cnt = int(entry.get("count", 0))
        if cnt <= 0:
            return 0.0
        return float(np.clip(float(entry.get("score_sum", 0.0)) / (cnt + self.prior_strength), -1.0, 1.0))

    def valence(self, key: str, *, context: str = "", default: float = 0.0) -> float:
        entry = self.entries.get(str(key))
        if entry is None or int(entry.get("count", 0)) <= 0:
            return float(default)
        return round(self._compute_valence(entry, context=context), 3)

    def classify(self, key: str, *, context: str = "") -> str:
        entry = self.entries.get(str(key))
        if entry is None or int(entry.get("count", 0)) <= 0:
            return "unknown"
        val = self._compute_valence(entry, context=context)
        if val >= self.positive_threshold:
            return "beneficial"
        if val <= self.negative_threshold:
            return "hazard"
        if int(entry.get("count", 0)) >= 2:
            return "neutral"
        return "unknown"

    def should_seek(self, key: str, *, context: str = "") -> bool:
        return self.classify(key, context=context) == "beneficial"

    def should_avoid(self, key: str, *, context: str = "") -> bool:
        return self.classify(key, context=context) == "hazard"

    def save_verified(self) -> None:
        if self.path is None or not self._pending_updates:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with file_lock(self.path.with_suffix(".lock")):
            raw = load_json_tolerant(self.path, {}) or {}
            if not isinstance(raw, dict):
                raw = {}
            entries = raw.setdefault("entries", {})
            for key, reward, deltas, ctx, vkey in self._pending_updates:
                slot = entries.get(key)
                if not isinstance(slot, dict):
                    slot = {
                        "pos": 0, "neg": 0, "neutral": 0, "score_sum": 0.0, "count": 0,
                        "contexts": {}, "visual_keys": [], "mean_effects": {},
                        "counter_examples": 0, "recent_scores": [],
                    }
                    entries[key] = slot
                self._apply_observation(slot, reward, deltas, ctx, vkey)
            atomic_write_json(self.path, raw, indent=2)
            self.load()
        self._pending_updates.clear()

    def summary(self) -> dict[str, Any]:
        beneficial: dict[str, float] = {}
        hazards: dict[str, float] = {}
        neutral: list[str] = []
        for k, entry in sorted(self.entries.items()):
            cls = self.classify(k)
            val = self.valence(k)
            if cls == "beneficial":
                beneficial[k] = val
            elif cls == "hazard":
                hazards[k] = val
            elif cls == "neutral":
                neutral.append(k)
        return {
            "tracked_objects": len(self.entries),
            "beneficial": beneficial,
            "hazards": hazards,
            "neutral": neutral,
        }
