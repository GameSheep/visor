"""Visor Core v2 — Single Unified Pure-Vision Closed-Loop Kernel.

Strict Single-Controller Architecture (ZERO fighting movement/obstacle loops):
  1. PureVisionAnalyzer   -> optical flow, DC-safe delta, wall-clip & visual fingerprint
  2. ActionVerifier       -> THE ONLY safety brake (cuts stall/wall-clip in <=0.50s)
     + RhythmMonitor      -> detects search-miss, efficiency drop, and sudden scene resets
  3. Unified Policy       -> ONE linear decision waterfall over ONE shared candidate pool:
       Stage 0: Continue active cooperative VLM/Playbook plan queue (if healthy)
       Stage 1: Tier 0 Playbook (1-shot VLM solution, 0 VLM calls!) & Verified Habit (<2ms)
       Stage 2: Tier 2 Async VLM Directive (diagnosis + behavior_bias + plan_steps + learned_rule)
       Stage 3: Unified Safe Pool Escape (ONLY if VLM vetoed/errored)
       Stage 4: Tier 1 Local 0.8B Calibrated Choice (~215ms, cooperates with behavior_bias)
       Stage 5: Tier 2 Async VLM Dispatch (immediate force=True on ANY anomaly/stall/spin!)
       Stage 6: Unified Safe Pool Fallback (ONLY if VLM disabled/unconfigured/quota-full)
  4. PureHIDActuator      -> THE ONLY key/mouse output (safe key whitelist + stop_all)

Architectural invariant: `kernel.py` creates ZERO `PrimitiveAction` objects itself.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .actuator import CommandSink, PureHIDActuator
from .contracts import (
    ActionEpisode,
    AnomalyKind,
    BehaviorBias,
    CoreConfig,
    FramePacket,
    PrimitiveAction,
    RhythmSnapshot,
    StrategyDirective,
    VisualFingerprint,
    VisualObservation,
)
from .memory import DistillationReport, ExperienceStore
from .tiers import Tier0Instinct, Tier1LocalDecider, Tier2VisionBrain
from .verifier import ActionVerifier, RhythmMonitor
from .vision import PureVisionAnalyzer, compose_before_after_jpeg

log = logging.getLogger(__name__)


@dataclass
class TickReport:
    """Observable telemetry emitted by every kernel tick."""

    seq: int
    state: str
    tier: int
    reason: str
    obs: VisualObservation
    active_action: PrimitiveAction | None = None
    completed_episode: ActionEpisode | None = None
    done: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


class VisorKernel:
    """Game-agnostic, 100% pure-vision autonomous control kernel (ONE unified controller)."""

    def __init__(
        self,
        cfg: CoreConfig,
        sink: CommandSink,
        *,
        store: ExperienceStore | None = None,
        tier1: Tier1LocalDecider | None = None,
        tier2: Tier2VisionBrain | None = None,
        drag_fn: Any = None,
        coord_size: tuple[int, int] | None = None,
        run_id: str | None = None,
    ) -> None:
        self.cfg = cfg
        self.run_id = run_id or datetime.now().strftime("%Y%m%d-%H%M%S")
        self.analyzer = PureVisionAnalyzer(wall_clip_threshold=cfg.wall_clip_threshold)
        self.actuator = PureHIDActuator(sink, cfg, drag_fn=drag_fn, coord_size=coord_size)
        self.verifier = ActionVerifier(cfg)
        self.rhythm = RhythmMonitor(cfg)
        self.store = store or ExperienceStore(cfg.memory_path, cfg)

        self.tier0 = Tier0Instinct(cfg)
        self.tier1 = tier1 or Tier1LocalDecider(cfg)
        self.tier2 = tier2 or Tier2VisionBrain(cfg)

        self.episodes: list[ActionEpisode] = []
        self.current_subgoal: str = ""
        self.done: bool = False

        self._active_habit_id: int | None = None
        self._last_keyframe: np.ndarray | None = None
        self._last_blocked_kind: str | None = None
        self._just_blocked: bool = False
        self._just_no_effect: bool = False
        self._just_uncertain: bool = False
        self._consecutive_blocks: int = 0
        self._consecutive_turns: int = 0
        self._turn_reversals: int = 0
        self._last_turn_kind: str = ""
        self._steps_since_vlm: int = 0
        self._grounded: bool = False
        self._last_save_ts: float = time.monotonic()
        self._prefetch_sent_for_action: bool = False
        self._yaw_debug_saved: int = 0
        self._plan_generation: int = 0
        self._tier1_escalated_for_idle: bool = False

        # Timeline input for the VLM: anchor frame (last frame the VLM saw as NOW) plus
        # sampled frames during execution, each captioned with relative time + action.
        self._tl_anchor_frame: np.ndarray | None = None
        self._tl_anchor_ts: float | None = None
        self._tl_marks: list[tuple[float, np.ndarray, str]] = []
        self._tl_last_sample_ts: float = -1e9

        # Cooperative StrategyDirective & 1-shot Playbook learning state
        self._active_directive: StrategyDirective | None = None
        self._directive_queue: list[PrimitiveAction] = []
        self._directive_ttl: int = 0
        self._directive_source_playbook_id: int | None = None
        self._directive_entry_fp: VisualFingerprint | None = None
        self._directive_trigger: AnomalyKind = "none"
        self._directive_verified_steps: list[PrimitiveAction] = []
        self._pending_vlm_trigger: AnomalyKind = "none"

        # Truth metrics
        self.habit_recalls: int = 0
        self.playbook_recalls: int = 0
        self.repeat_vetoes: int = 0
        self.vlm_rescues: int = 0
        self.rhythm_interventions: int = 0

    @property
    def active_directive(self) -> StrategyDirective | None:
        return self._active_directive

    @property
    def current_behavior_bias(self) -> BehaviorBias:
        if self._active_directive is not None and self._directive_ttl > 0:
            return self._active_directive.behavior_bias
        return "default"

    def _start_action(
        self,
        action: PrimitiveAction,
        obs: VisualObservation,
        frame: np.ndarray,
        *,
        habit_id: int | None = None,
    ) -> None:
        dur = self.actuator.start_primitive(action, obs.width, obs.height)
        self.verifier.begin(action, self.cfg.goal, obs, frame, dur)
        self._active_habit_id = habit_id
        self._prefetch_sent_for_action = False
        self._tier1_escalated_for_idle = False
        if action.subgoal:
            self.current_subgoal = action.subgoal
        # First action of a round: the frame it starts from is the round's timeline origin.
        if self._tl_anchor_frame is None:
            self._tl_anchor_frame = frame.copy()
            self._tl_anchor_ts = obs.ts
            self._tl_last_sample_ts = obs.ts

    @staticmethod
    def _timeline_action_label(action: PrimitiveAction) -> str:
        k = action.kind
        if k == "press_key":
            return f"press_key {action.key or '?'}"
        if k in ("click_norm", "right_click_norm"):
            u, v = action.target_norm or (0.0, 0.0)
            return f"{k} [{u:.2f},{v:.2f}]"
        if action.angle_deg and action.angle_deg > 0 and k in (
            "turn_left", "turn_right", "back_and_turn_left", "back_and_turn_right"
        ):
            return f"{k} {action.angle_deg:.0f}deg {action.duration_s:.1f}s"
        return f"{k} {action.duration_s:.1f}s"

    def _timeline_rel(self, ts: float) -> float:
        base = self._tl_anchor_ts if self._tl_anchor_ts is not None else ts
        return max(0.0, ts - base)

    def _timeline_maybe_sample(self, obs: VisualObservation, frame: np.ndarray) -> None:
        """While an action executes, keep a frame every cfg.vlm_timeline_sample_s."""
        if not self.cfg.vlm_timeline_enabled:
            return
        if self._tl_marks and len(self._tl_marks) >= 16:
            self._tl_marks = self._tl_marks[-15:]
        interval = max(0.15, float(self.cfg.vlm_timeline_sample_s))
        if obs.ts - self._tl_last_sample_ts < interval:
            return
        act = self.verifier.active.action if self.verifier.active is not None else None
        if act is None:
            return
        cap = f"T+{self._timeline_rel(obs.ts):.1f}s holding {self._timeline_action_label(act)}"
        self._tl_marks.append((obs.ts, frame.copy(), cap))
        self._tl_last_sample_ts = obs.ts

    def _timeline_mark_episode(self, obs: VisualObservation, frame: np.ndarray, ep: ActionEpisode) -> None:
        if not self.cfg.vlm_timeline_enabled:
            return
        cap = (
            f"T+{self._timeline_rel(obs.ts):.1f}s {self._timeline_action_label(ep.action)}"
            f" => {ep.verdict}"
        )
        # A sample taken milliseconds earlier on this same tick is redundant — replace it.
        if self._tl_marks and abs(self._tl_marks[-1][0] - obs.ts) <= 0.06:
            self._tl_marks[-1] = (obs.ts, frame.copy(), cap)
        else:
            self._tl_marks.append((obs.ts, frame.copy(), cap))
        self._tl_last_sample_ts = obs.ts

    def _build_timeline(
        self, obs: VisualObservation, frame: np.ndarray
    ) -> list[tuple[np.ndarray, str]] | None:
        """Chronological tiles since the last VLM decision: origin -> samples -> NOW."""
        if not self.cfg.vlm_timeline_enabled:
            return None
        if self._tl_anchor_frame is None or self._tl_anchor_ts is None:
            return None
        anchor_ts = self._tl_anchor_ts
        now_ts = obs.ts
        origin = (
            self._tl_anchor_frame,
            f"T+0.0s START (last decision, view={self.cfg.control_mode})",
        )
        middle = [
            (f, c)
            for (ts, f, c) in self._tl_marks
            if anchor_ts + 0.04 < ts < now_ts - 0.04
        ]
        now_pair = (frame.copy(), f"NOW T+{max(0.0, now_ts - anchor_ts):.1f}s")
        max_frames = max(2, int(self.cfg.vlm_timeline_max_frames))
        items = [origin] + middle + [now_pair]
        if len(items) > max_frames:
            if max_frames <= 2:
                items = [origin, now_pair]
            else:
                need = max_frames - 2
                picked: list[tuple[np.ndarray, str]] = []
                if need >= len(middle):
                    picked = middle
                else:
                    seen: set[int] = set()
                    for i in range(need):
                        idx = int(round(i * (len(middle) - 1) / max(1, need - 1)))
                        if idx not in seen:
                            seen.add(idx)
                            picked.append(middle[idx])
                    j = 0
                    while len(picked) < need and j < len(middle):
                        if j not in seen:
                            seen.add(j)
                            picked.append(middle[j])
                        j += 1
                    order = {id(x): k for k, x in enumerate(middle)}
                    picked.sort(key=lambda x: order.get(id(x), 0))
                items = [origin] + picked[:need] + [now_pair]
        # 5 tiles is not a full grid: metrics already ensure max is even; guard any custom max.
        if len(items) == 5:
            items = [items[0], items[1], items[3], items[4]]
        return items

    def _maybe_dump_yaw_debug(self, obs: VisualObservation, frame: np.ndarray) -> None:
        """Save a few consecutive frame pairs where a turn's yaw could not be measured.

        Orbit-camera parallax is the one real-game effect the simulator cannot reproduce; if
        the pixel estimator fails on a live turn these JPEGs are the evidence needed to tune
        it. Bounded to 16 pairs per run and only when run_log_dir is configured.
        """
        st = self.verifier.active
        if st is None or not self.cfg.run_log_dir:
            return
        if st.action.kind not in (
            "turn_left", "turn_right", "scan_around", "back_and_turn_left", "back_and_turn_right"
        ):
            return
        if obs.motion.yaw_measured or self._yaw_debug_saved >= 16:
            return
        prev = st.last_frame if st.last_frame is not None else st.before_frame
        if prev is None:
            return
        try:
            out_dir = Path(self.cfg.run_log_dir) / self.run_id / "yaw_debug"
            out_dir.mkdir(parents=True, exist_ok=True)
            self._yaw_debug_saved += 1
            jpeg = compose_before_after_jpeg(
                prev,
                frame,
                label_before=f"PREV tick ({st.action.kind})",
                label_now="NOW (yaw unmeasurable)",
            )
            (out_dir / f"yaw_fail_{self._yaw_debug_saved:02d}.jpg").write_bytes(jpeg)
        except Exception:  # pragma: no cover - diagnostics must never break control
            self._yaw_debug_saved = 16

    def tick(self, packet: FramePacket) -> TickReport:
        """Process ONE raw BGR pixel frame and advance the single unified closed loop."""
        obs = self.analyzer.analyze(packet)
        if self.done:
            self.actuator.brake()
            return TickReport(seq=obs.seq, state="DONE", tier=0, reason="任务已完成", obs=obs, done=True)

        if (obs.ts - self._last_save_ts) >= self.cfg.save_interval_s:
            self.store.save()
            self._last_save_ts = obs.ts

        completed_ep: ActionEpisode | None = None

        # ==================================================================
        # 1. THE ONLY SAFETY BRAKE & GROUND-TRUTH VERIFIER
        # ==================================================================
        if self.verifier.is_busy:
            active_before_frame = self.verifier.active.before_frame if self.verifier.active else None
            active_action = self.verifier.active.action if self.verifier.active else None
            self._timeline_maybe_sample(obs, packet.frame)
            self._maybe_dump_yaw_debug(obs, packet.frame)
            verdict, needs_phase2, ep = self.verifier.update(obs, packet.frame)

            if verdict == "RUNNING":
                if needs_phase2 and active_action is not None:
                    p2_dur = self.actuator.start_second_phase_turn(active_action, obs.width, obs.height)
                    self.verifier.enter_phase2(obs.ts, p2_dur)
                    return TickReport(
                        seq=obs.seq,
                        state="PHASE2_TURN",
                        tier=active_action.source_tier,
                        reason=f"脱困二段转向: {active_action.kind}({active_action.angle_deg:.0f}°)",
                        obs=obs,
                        active_action=active_action,
                    )
                return TickReport(
                    seq=obs.seq,
                    state="EXECUTING",
                    tier=active_action.source_tier if active_action else 0,
                    reason=f"执行中({active_action.kind if active_action else 'none'}) | {obs.summary_text()}",
                    obs=obs,
                    active_action=active_action,
                )

            # Action completed OR braked -> release keys immediately!
            if verdict == "BLOCKED":
                self.actuator.brake()
            else:
                self.actuator.finish_primitive()

            if ep is not None:
                completed_ep = ep
                self.episodes.append(ep)
                self._timeline_mark_episode(obs, packet.frame, ep)
                self.rhythm.observe_episode(ep)
                self.store.record_episode(ep, recalled_habit_id=self._active_habit_id)
                if active_before_frame is not None:
                    self._last_keyframe = active_before_frame
                self._active_habit_id = None
                self._update_post_episode_state(ep)

        # ==================================================================
        # 2. THE ONLY UNIFIED DECISION WATERFALL (ZERO COMPETING CONTROLLERS)
        # ==================================================================
        rhythm_snap = self.rhythm.snapshot()
        anomaly_kind, stuck_alert = self._diagnose_stuck_or_spin(obs, rhythm_snap)
        reground_due = (
            self.cfg.vlm_enabled
            and self.tier2.configured
            and self.cfg.vlm_reground_every_steps > 0
            and self._steps_since_vlm >= self.cfg.vlm_reground_every_steps
            and not self._directive_queue
        )
        urgent_vlm_rescue = (anomaly_kind != "none") and self.cfg.vlm_enabled and self.tier2.configured

        # Stage 0: Finish the plan the brain already committed to.
        # A multi-step plan was written by the VLM after looking at this very scene, so its
        # remaining steps run back-to-back until the verifier reports a real physical failure
        # (BLOCKED / NO_EFFECT / UNCERTAIN clears the queue in `_update_post_episode_state`).
        # Heuristics (center-blocked, spin counters) must never veto a queued step: that only
        # threw the plan away and paid another 2s cloud round-trip after every turn — the VLM
        # then saw a single tiny turn, answered "turn again", and the loop spun in place.
        if self._directive_queue:
            next_step = self._directive_queue.pop(0)
            is_pb = self._directive_source_playbook_id is not None
            if not is_pb:
                # Each executed plan step counts toward the next VLM re-look: once the plan
                # is done, the brain must see the new frame before anything else decides.
                self._steps_since_vlm += 1
            self._start_action(next_step, obs, packet.frame, habit_id=None)
            return TickReport(
                seq=obs.seq,
                state="TIER0_PLAYBOOK_STEP" if is_pb else "DIRECTIVE_STEP",
                tier=0 if is_pb else 2,
                reason=f"配合执行计划后续步骤: {next_step.kind} ({next_step.subgoal or self.current_subgoal})",
                obs=obs,
                active_action=next_step,
                completed_episode=completed_ep,
                meta={"remaining_steps": len(self._directive_queue)},
            )

        # Stage 1A: Tier 0 One-Shot Playbook Recall (<2ms, 0 VLM calls! Even intercepts recurring anomalies!)
        pb_dec = self.tier0.recall_playbook(
            obs,
            self.store,
            goal=self.cfg.goal,
            trigger_kind=anomaly_kind,
        )
        if pb_dec.action is not None and pb_dec.directive is not None:
            self.playbook_recalls += 1
            self._grounded = True
            self._just_blocked = False
            self._just_no_effect = False
            self._just_uncertain = False
            self.rhythm.mark_intervened()
            self._active_directive = pb_dec.directive
            self._directive_queue = list(pb_dec.directive.plan_steps[1:])
            self._directive_ttl = pb_dec.directive.ttl_steps
            self._directive_source_playbook_id = pb_dec.meta.get("playbook_id")
            self._directive_entry_fp = None
            self._directive_verified_steps = []
            self._start_action(pb_dec.action, obs, packet.frame, habit_id=None)
            return TickReport(
                seq=obs.seq,
                state="TIER0_PLAYBOOK",
                tier=0,
                reason=pb_dec.reason,
                obs=obs,
                active_action=pb_dec.action,
                completed_episode=completed_ep,
                meta=pb_dec.meta,
            )

        # Stage 1B: Tier 0 Verified Single-Action Habit Recall (<2ms, bypassed if stuck/reground due)
        if not urgent_vlm_rescue and not reground_due:
            h_dec = self.tier0.recall_habit(
                obs,
                self.store,
                goal=self.cfg.goal,
                just_blocked=self._just_blocked,
            )
            if h_dec.action is not None:
                habit_id = h_dec.meta.get("habit_id")
                self.habit_recalls += 1
                self._grounded = True
                self._steps_since_vlm += 1
                self._consume_directive_ttl()
                self._start_action(h_dec.action, obs, packet.frame, habit_id=habit_id)
                return TickReport(
                    seq=obs.seq,
                    state="TIER0_HABIT",
                    tier=0,
                    reason=h_dec.reason,
                    obs=obs,
                    active_action=h_dec.action,
                    completed_episode=completed_ep,
                    meta=h_dec.meta,
                )

        # Stage 2: Adopt Pending Async Tier 2 VLM Directive (Generation + Freshness + Blacklist + Anti-PingPong)
        vlm_failed_or_vetoed = False
        oscillation_break = False
        vlm_dec = self.tier2.poll(
            obs,
            self.store,
            expected_generation=self._plan_generation,
            last_turn_kind=self._last_turn_kind,
            turn_reversals=self._turn_reversals,
        )
        if vlm_dec is not None:
            if vlm_dec.meta.get("oscillation_veto"):
                self.repeat_vetoes += 1
                self._plan_generation += 1
                oscillation_break = True
                vlm_failed_or_vetoed = True
                log.info("DeepSeek 返回被否决: %s", vlm_dec.reason)
            elif vlm_dec.meta.get("vetoed"):
                self.repeat_vetoes += 1
                self._plan_generation += 1
                self._just_blocked = True
                self._consecutive_blocks = max(1, self._consecutive_blocks + 1)
                vlm_failed_or_vetoed = True
                log.info("DeepSeek 返回被否决: %s", vlm_dec.reason)
            elif vlm_dec.meta.get("vlm_error"):
                vlm_failed_or_vetoed = True
                log.warning("DeepSeek 调用失败: %s", vlm_dec.reason)
            elif vlm_dec.action is not None:
                self._grounded = True
                self._just_blocked = False
                self._just_no_effect = False
                self._just_uncertain = False
                # One VLM-initiated step has now been taken: once its plan (if any) finishes,
                # the next idle tick re-grounds on the VLM immediately (vlm_reground_every_steps=1).
                self._steps_since_vlm = 1
                self.rhythm.mark_intervened()
                directive = vlm_dec.directive
                raw = vlm_dec.meta.get("raw") or {}
                plan_lbl = (
                    " → ".join(a.short_label() for a in directive.plan_steps)
                    if directive is not None and directive.plan_steps
                    else vlm_dec.action.short_label()
                )
                log.info(
                    "DeepSeek %.2fs | 目标: %s | 执行: %s | 看图: %s",
                    vlm_dec.latency_ms / 1000.0,
                    (directive.subgoal if directive is not None else "") or "-",
                    plan_lbl,
                    str(raw.get("observation") or "")[:90],
                )
                if directive is not None and directive.learned_rule:
                    self.store.add_lesson_realtime(directive.learned_rule)
                if vlm_dec.action.kind == "done":
                    self.store.save()
                    self.actuator.brake()
                    self.done = True
                    return TickReport(
                        seq=obs.seq,
                        state="DONE",
                        tier=2,
                        reason=vlm_dec.reason,
                        obs=obs,
                        completed_episode=completed_ep,
                        done=True,
                        meta=vlm_dec.meta,
                    )
                if directive is not None:
                    self._active_directive = directive
                    self._directive_queue = list(directive.plan_steps[1:])
                    self._directive_ttl = directive.ttl_steps
                    self._directive_source_playbook_id = None
                    self._directive_entry_fp = obs.fingerprint
                    self._directive_trigger = self._pending_vlm_trigger
                    self._directive_verified_steps = []
                self._start_action(vlm_dec.action, obs, packet.frame, habit_id=None)
                return TickReport(
                    seq=obs.seq,
                    state="TIER2_VLM",
                    tier=2,
                    reason=vlm_dec.reason,
                    obs=obs,
                    active_action=vlm_dec.action,
                    completed_episode=completed_ep,
                    meta=vlm_dec.meta,
                )

        # Stage 3: Unified Safe Pool Escape ONLY when VLM was vetoed (poisoned/ping-pong) or errored
        if vlm_failed_or_vetoed:
            esc = self._select_from_unified_pool(obs)
            self._just_blocked = False
            self._just_no_effect = False
            self._just_uncertain = False
            if oscillation_break:
                self._turn_reversals = 0
                self._consecutive_turns = 0
            self._plan_generation += 1
            self._start_action(esc.action, obs, packet.frame, habit_id=None)  # type: ignore[arg-type]
            return TickReport(
                seq=obs.seq,
                state="TIER0_SAFE_ESCAPE",
                tier=0,
                reason=esc.reason,
                obs=obs,
                active_action=esc.action,
                completed_episode=completed_ep,
                meta=esc.meta,
            )

        # Stage 4: Tier 1 Local 0.8B Calibrated Choice (~215ms, cooperates with active VLM behavior_bias!)
        # Never let the tiny local model make the call when the verifier itself could not tell what
        # happened — UNCERTAIN goes straight to the VLM with both frames.
        need_grounding = (
            (not self._grounded and self.tier2.configured and self.cfg.vlm_enabled)
            or urgent_vlm_rescue
            or reground_due
            or self._just_blocked
            or self._just_no_effect
            or self._just_uncertain
            or self._consecutive_blocks >= 2
        )
        if not self.tier2.is_busy and not self._tier1_escalated_for_idle and not self._just_uncertain:
            t1_dec = self.tier1.decide(
                obs,
                self.store,
                goal=self.cfg.goal,
                current_subgoal=self.current_subgoal,
                recent_episodes=self.episodes,
                need_visual_grounding=need_grounding,
                active_directive=self._active_directive if self._directive_ttl > 0 else None,
            )
            if t1_dec.action is not None and not t1_dec.escalate:
                self._steps_since_vlm += 1
                self._consume_directive_ttl()
                self._start_action(t1_dec.action, obs, packet.frame, habit_id=None)
                return TickReport(
                    seq=obs.seq,
                    state="TIER1_08B",
                    tier=1,
                    reason=t1_dec.reason,
                    obs=obs,
                    active_action=t1_dec.action,
                    completed_episode=completed_ep,
                    meta=t1_dec.meta,
                )
            self._tier1_escalated_for_idle = True

        # Stage 5: Tier 2 Async Cloud VLM (immediate force=True on ANY anomaly/stall/spin/rhythm drop!)
        if self.cfg.vlm_enabled and self.tier2.configured:
            force_now = bool(
                urgent_vlm_rescue or reground_due or self._just_blocked
                or self._just_no_effect or self._just_uncertain
            )
            dispatched = self._dispatch_tier2(
                obs,
                packet.frame,
                force=force_now,
                stuck_alert=stuck_alert,
                rhythm_snap=rhythm_snap,
                trigger_kind=anomaly_kind,
            )
            if dispatched and urgent_vlm_rescue:
                self.vlm_rescues += 1
                if anomaly_kind in ("search_miss", "rhythm_degraded"):
                    self.rhythm_interventions += 1
            if dispatched or self.tier2.is_busy:
                return TickReport(
                    seq=obs.seq,
                    state="TIER2_THINKING",
                    tier=2,
                    reason=(
                        f"检测到异常[{anomaly_kind}]({stuck_alert[:38]})，立即呼叫视觉大模型介入"
                        if stuck_alert
                        else "异步呼叫视觉大模型对比前后帧规划中（保持安全停候，不盲撞）"
                    ),
                    obs=obs,
                    completed_episode=completed_ep,
                    meta={"anomaly": anomaly_kind, "stuck_alert": stuck_alert} if stuck_alert else {},
                )
            if self.tier2.in_cooldown(obs.ts):
                return TickReport(
                    seq=obs.seq,
                    state="TIER2_COOLDOWN",
                    tier=2,
                    reason="等待视觉大模型节流冷却结束（保持停候，不与上一拍规划打架）",
                    obs=obs,
                    completed_episode=completed_ep,
                )

        # Stage 6: Unified Safe Pool Fallback (ONLY when VLM is disabled / unconfigured / quota-exhausted)
        fb = self._select_from_unified_pool(obs)
        self._just_blocked = False
        self._just_no_effect = False
        self._just_uncertain = False
        self._consume_directive_ttl()
        self._start_action(fb.action, obs, packet.frame, habit_id=None)  # type: ignore[arg-type]
        return TickReport(
            seq=obs.seq,
            state="TIER0_POOL_FALLBACK",
            tier=0,
            reason=fb.reason,
            obs=obs,
            active_action=fb.action,
            completed_episode=completed_ep,
            meta=fb.meta,
        )

    def _consume_directive_ttl(self) -> None:
        if self._directive_ttl > 0:
            self._directive_ttl -= 1
            if self._directive_ttl <= 0 and not self._directive_queue:
                self._active_directive = None

    def _diagnose_stuck_or_spin(
        self, obs: VisualObservation, rhythm: RhythmSnapshot
    ) -> tuple[AnomalyKind, str]:
        """Detect inability to proceed: blocked, NO_EFFECT, search-miss, rhythm drop, or spin loop."""
        if self._just_blocked:
            return (
                "stuck_blocked",
                f"上一步动作 {self._last_blocked_kind or ''} 物理受阻(连堵{max(1, self._consecutive_blocks)}次)",
            )
        if self._just_no_effect:
            return (
                "no_effect",
                "上一步操作/点击未引起预期画面变化(NO_EFFECT)，可能点偏目标或缺少前提，请视觉大模型直接定位坐标或改方案",
            )
        if rhythm.anomaly == "search_miss":
            return "search_miss", rhythm.reason
        if rhythm.anomaly == "rhythm_degraded":
            return "rhythm_degraded", rhythm.reason
        if self._turn_reversals >= 1:
            return (
                "spin_loop",
                f"检测到左右往复转向({self._turn_reversals}次)未前进，请视觉大模型直接定方向并前移",
            )
        if self._consecutive_turns >= 2:
            return (
                "spin_loop",
                f"已连续原地转向 {self._consecutive_turns} 次未前进：若是在环顾找出口，请每次转 1~2 秒看完整一圈；"
                "看到门/出口/楼梯就对准它走过去；若四周都是墙，先退一步或换方向。",
            )
        if self._just_uncertain:
            return (
                "uncertain",
                "上一步动作的纯像素证据不足以判定是否生效（效果不明确），请直接对比左右两帧判断上一步到底发生了什么，并给出下一步",
            )
        return "none", ""

    def _update_post_episode_state(self, ep: ActionEpisode) -> None:
        self._just_blocked = False
        self._just_no_effect = False
        self._just_uncertain = False

        # Turn bookkeeping is about what was COMMANDED, not whether pixels could verify it:
        # a run of turn attempts without any translation in between is a spin regardless of
        # each turn's verdict. back_and_turn_* and scan_around count too — leaving them out
        # let the escape pool repeat the same 135-degree turn four times in a row.
        turn_kind = ep.action.kind in (
            "turn_left", "turn_right", "scan_around", "back_and_turn_left", "back_and_turn_right"
        )
        # NOTE: turn actions from the VLM are plain timed holds (angle_deg = 0), so there is no
        # requested angle to calibrate against any more; actuator.observe_turn stays available
        # for callers that still request angles explicitly.

        if ep.verdict in ("BLOCKED", "NO_EFFECT", "UNCERTAIN"):
            # Any non-success invalidates whatever queued plan assumed the old state.
            self._directive_queue.clear()
            self._directive_entry_fp = None
            self._directive_verified_steps.clear()
            if self._directive_source_playbook_id is not None and ep.verdict != "UNCERTAIN":
                self.store.demote_playbook(self._directive_source_playbook_id)
                self._directive_source_playbook_id = None
            self._active_directive = None
            self._directive_ttl = 0

        if ep.verdict == "BLOCKED":
            self._just_blocked = True
            self._last_blocked_kind = ep.action.kind
            self._plan_generation += 1
            self._consecutive_blocks += 1
            self._consecutive_turns = 0
            self._turn_reversals = 0
            self._last_turn_kind = ""
            return

        if ep.verdict == "NO_EFFECT":
            self._just_no_effect = True
            self._plan_generation += 1
            if turn_kind:
                self._note_turn(ep.action.kind)
            return

        if ep.verdict == "UNCERTAIN":
            # We do not know whether the action worked: do not guess here — force a VLM review.
            self._just_uncertain = True
            self._plan_generation += 1
            if turn_kind:
                self._note_turn(ep.action.kind)
            return

        if ep.verdict == "SUCCESS":
            self._last_blocked_kind = None

            # Real-time 1-shot learning: once a VLM directive's plan completes with SUCCESS,
            # consolidate it immediately into a Playbook so next time Tier 0 handles it with 0 VLM calls!
            if self._directive_entry_fp is not None and self._active_directive is not None:
                self._directive_verified_steps.append(ep.action)
                if not self._directive_queue:
                    self.store.record_vlm_resolution(
                        goal=self.cfg.goal,
                        trigger_kind=self._directive_trigger,
                        entry_fp=self._directive_entry_fp,
                        directive=self._active_directive,
                        verified_steps=self._directive_verified_steps,
                    )
                    self._directive_entry_fp = None
                    self._directive_verified_steps = []
            elif self._directive_source_playbook_id is not None and not self._directive_queue:
                self.store.reinforce_playbook(self._directive_source_playbook_id)
                self._directive_source_playbook_id = None

            progress_kinds = ("walk_forward", "click_norm", "right_click_norm", "press_key")
            if self.cfg.control_mode == "2d":
                progress_kinds = (
                    "walk_forward",
                    "step_back",
                    "strafe_left",
                    "strafe_right",
                    "click_norm",
                    "right_click_norm",
                    "press_key",
                )
            if ep.action.kind in progress_kinds:
                self._consecutive_blocks = 0
                self._consecutive_turns = 0
                self._turn_reversals = 0
                self._last_turn_kind = ""
            elif turn_kind:
                self._note_turn(ep.action.kind)
            return

    @staticmethod
    def _turn_direction(kind: str) -> str:
        if kind in ("turn_left", "back_and_turn_left"):
            return "turn_left"
        if kind in ("turn_right", "back_and_turn_right", "scan_around"):
            return "turn_right"
        return kind

    def _note_turn(self, kind: str) -> None:
        direction = self._turn_direction(kind)
        if {self._last_turn_kind, direction} == {"turn_left", "turn_right"}:
            self._turn_reversals += 1
        self._consecutive_turns += 1
        self._last_turn_kind = direction

    def _select_from_unified_pool(self, obs: VisualObservation):
        return self.tier0.select_safe_action(
            obs,
            self.store,
            current_subgoal=self.current_subgoal,
            just_blocked=self._just_blocked,
            consecutive_blocks=max(1, self._consecutive_blocks) if self._just_blocked else self._consecutive_blocks,
            last_blocked_kind=self._last_blocked_kind,
            last_turn_kind=self._last_turn_kind,
            turn_reversals=self._turn_reversals,
            consecutive_turns=self._consecutive_turns,
            behavior_bias=self.current_behavior_bias,
        )

    def _dispatch_tier2(
        self,
        obs: VisualObservation,
        frame: np.ndarray,
        *,
        force: bool = False,
        before_frame_override: np.ndarray | None = None,
        stuck_alert: str = "",
        rhythm_snap: RhythmSnapshot | None = None,
        trigger_kind: AnomalyKind = "none",
    ) -> bool:
        dir_txt = ""
        if self._active_directive is not None and self._directive_ttl > 0:
            dir_txt = (
                f"bias={self._active_directive.behavior_bias}, "
                f"subgoal={self._active_directive.subgoal}, "
                f"diagnosis={self._active_directive.diagnosis}"
            )
        r_txt = rhythm_snap.summary_text() if (rhythm_snap is not None and rhythm_snap.window_episodes > 0) else ""
        audit_dir = (Path(self.cfg.run_log_dir) / self.run_id) if self.cfg.run_log_dir else None
        timeline = self._build_timeline(obs, frame)
        ok = self.tier2.dispatch_async(
            before_frame=before_frame_override if before_frame_override is not None else self._last_keyframe,
            current_frame=frame,
            timeline=timeline,
            obs=obs,
            goal=self.cfg.goal,
            current_subgoal=self.current_subgoal,
            recent_episodes=self.episodes,
            blacklisted=self.store.blacklisted_actions_here(obs.fingerprint),
            lessons=self.store.prompt_lessons(5),
            stall_streak=self._consecutive_blocks,
            now=obs.ts,
            force=force,
            generation=self._plan_generation,
            stuck_alert=stuck_alert,
            rhythm_text=r_txt,
            active_directive_text=dir_txt,
            audit_dir=audit_dir,
        )
        if ok:
            self._pending_vlm_trigger = trigger_kind
            # Next round's timeline starts from the NOW frame this call just saw.
            self._tl_anchor_frame = frame.copy()
            self._tl_anchor_ts = obs.ts
            self._tl_marks = []
            self._tl_last_sample_ts = obs.ts
        return ok

    def finish(self, *, write_report: bool = True) -> DistillationReport:
        """Stop all inputs cleanly, distill learned experience, and return truth report."""
        self.actuator.brake()
        report_dir = (Path(self.cfg.run_log_dir) / self.run_id) if write_report else None
        return self.store.distill_session(
            run_id=self.run_id,
            goal=self.cfg.goal,
            episodes=self.episodes,
            vlm_calls=self.tier2.calls,
            local_08b_calls=self.tier1.calls,
            habit_recalls=self.habit_recalls,
            repeat_vetoes=self.repeat_vetoes,
            playbook_recalls=self.playbook_recalls,
            rhythm_interventions=self.rhythm_interventions,
            report_dir=report_dir,
        )
