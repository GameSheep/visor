"""Unified, Unbypassable Pure-Vision Action Verifier ("Action -> Expected -> Actual").

Every action from ANY tier (Tier 0 instinct, Tier 1 0.8B, Tier 2 DeepSeek VLM)
is supervised by this single ground-truth verifier:
  - Movement: ONE sustained (median) progress signal. If sustained progress stays
    below the floor for `cfg.stall_check_s` (~0.5s) the movement keys are cut
    immediately (`BLOCKED`) — physically impossible to keep pushing into a wall.
    A hold that runs to its full duration without being cut is `SUCCESS`.
  - Turn: an open-loop key hold. Pixels can only honestly say whether the view
    changed (`SUCCESS` = 视角已变化 / `NO_EFFECT` = 画面几乎没变). How far it turned
    and what to do next is judged by the VLM from BEFORE/NOW itself.
  - UI interactions: judged by frame delta (`SUCCESS` / `NO_EFFECT`).

Yaw estimation still accumulates per-episode telemetry for logs and turn-rate
calibration, but it never decides a verdict.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .vision import measure_yaw_deg_between
from .contracts import (
    ActionEpisode,
    ActionVerdict,
    AnomalyKind,
    CoreConfig,
    PrimitiveAction,
    RhythmSnapshot,
    VisualObservation,
)


@dataclass
class ActiveActionState:
    """In-flight telemetry for the single currently executing primitive."""

    action: PrimitiveAction
    goal: str
    before_obs: VisualObservation
    before_frame: np.ndarray
    started_ts: float
    phase_end_ts: float
    phase: int = 1  # 1 = primary; 2 = turn phase of back_and_turn_*
    ticks: int = 0
    speed_samples: list[float] = field(default_factory=list)
    forward_samples: list[float] = field(default_factory=list)
    trans2d_samples: list[float] = field(default_factory=list)
    delta_samples: list[float] = field(default_factory=list)
    net_yaw_px: float = 0.0
    net_yaw_deg: float = 0.0
    yaw_measured_ticks: int = 0
    turn_started_ts: float | None = None
    last_frame: np.ndarray | None = None
    peak_wall_clip: float = 0.0
    low_motion_since: float | None = None


class ActionVerifier:
    """Supervises one active primitive at a time using strictly pure-vision feedback."""

    def __init__(self, cfg: CoreConfig) -> None:
        self._cfg = cfg
        self._active: ActiveActionState | None = None
        self._episode_seq: int = 0

    @property
    def active(self) -> ActiveActionState | None:
        return self._active

    @property
    def is_busy(self) -> bool:
        return self._active is not None

    def begin(
        self,
        action: PrimitiveAction,
        goal: str,
        obs: VisualObservation,
        frame: np.ndarray,
        phase_duration_s: float,
    ) -> None:
        turn_like = action.kind in (
            "turn_left", "turn_right", "scan_around", "back_and_turn_left", "back_and_turn_right"
        )
        self._active = ActiveActionState(
            action=action,
            goal=goal,
            before_obs=obs,
            before_frame=frame.copy(),
            started_ts=obs.ts,
            phase_end_ts=obs.ts + max(0.05, phase_duration_s),
            phase=1,
            turn_started_ts=None if action.kind in ("back_and_turn_left", "back_and_turn_right") else (
                obs.ts if turn_like else None
            ),
        )

    def enter_phase2(self, now_ts: float, phase2_duration_s: float) -> None:
        if self._active is not None:
            self._active.phase = 2
            self._active.phase_end_ts = now_ts + max(0.10, phase2_duration_s)
            self._active.low_motion_since = None
            self._active.turn_started_ts = now_ts

    def cancel(self, obs: VisualObservation, detail: str = "interrupted") -> ActionEpisode | None:
        if self._active is None:
            return None
        return self._finalize(obs, "INTERRUPTED", detail)

    def update(
        self, obs: VisualObservation, frame: np.ndarray | None = None
    ) -> tuple[ActionVerdict, bool, ActionEpisode | None]:
        """Inspect current visual frame against the active action's expected effect.

        Returns `(verdict, needs_phase2, completed_episode)`:
          - `verdict == "RUNNING"` and `needs_phase2 == False`: keep going
          - `verdict == "RUNNING"` and `needs_phase2 == True`: switch `back_and_turn_*` to phase 2
          - `verdict in ("SUCCESS", "BLOCKED", "NO_EFFECT", "UNCERTAIN")`: action ended
        """
        st = self._active
        if st is None:
            return "SUCCESS", False, None

        m = obs.motion
        st.ticks += 1
        if frame is not None:
            st.last_frame = frame
        eff_speed = max(m.trans_2d_px, m.visual_speed) if self._cfg.control_mode == "2d" else max(m.forward_expansion, m.visual_speed)
        st.speed_samples.append(eff_speed)
        st.forward_samples.append(m.forward_expansion)
        st.trans2d_samples.append(m.trans_2d_px)
        st.delta_samples.append(m.frame_delta)
        st.net_yaw_px += m.yaw_shift_px
        st.net_yaw_deg += m.yaw_deg
        if m.yaw_measured:
            st.yaw_measured_ticks += 1
        st.peak_wall_clip = max(st.peak_wall_clip, m.wall_clip_score)

        elapsed = max(0.0, obs.ts - st.started_ts)
        kind = st.action.kind
        expected = st.action.expected_effect

        # ---- Movement safety: ONE sustained-progress signal, judged by its median ----
        # A single camera-bounce frame (spring-arm jolt when pressing into a crate/pillar) is
        # ignored by the median; a real advance keeps the median above the floor. If sustained
        # progress stays below the floor for stall_check_s, cut the movement keys immediately.
        series, floor = self._motion_series(st, kind, expected)
        if series is not None and len(series) >= 1:
            win = max(2, int(round(self._cfg.stall_check_s / max(0.02, self._cfg.tick_interval_s))))
            recent = series[-win:]
            sustained = float(np.median(recent))
            if sustained < floor:
                if st.low_motion_since is None:
                    # If every sample so far is below the floor, the stall began at action start.
                    st.low_motion_since = st.started_ts if len(series) <= win else obs.ts
                stalled_for = obs.ts - st.low_motion_since
                if stalled_for >= self._cfg.stall_check_s:
                    ep = self._finalize(
                        obs,
                        "BLOCKED",
                        f"持续无有效位移刹停({kind} 近{len(recent)}帧中位速={sustained:.2f} < {floor:.2f})",
                    )
                    return "BLOCKED", False, ep
            else:
                st.low_motion_since = None

        # ---------------- PHASE 1 -> PHASE 2 TRANSITION (back_and_turn_*) ----------------
        if kind in ("back_and_turn_left", "back_and_turn_right") and st.phase == 1:
            if obs.ts >= st.phase_end_ts:
                return "RUNNING", True, None
            return "RUNNING", False, None

        # ---------------- NORMAL COMPLETION AT DURATION END ----------------
        # Always observe at least 1 post-start frame before concluding synchronous drags/clicks
        if obs.ts < st.phase_end_ts or st.ticks < 1:
            return "RUNNING", False, None

        # ---- Direct whole-action rotation check (for turns) ----
        # Per-tick yaw can miss a tick on low-texture views; before/after frames of the same
        # turn usually still match. When tick coverage is poor, trust the direct measurement
        # so the turn verdict and the live turn-rate calibration are not fooled.
        if st.last_frame is not None and kind in (
            "turn_left", "turn_right", "scan_around", "back_and_turn_left", "back_and_turn_right"
        ):
            coverage = st.yaw_measured_ticks / max(1, st.ticks)
            if coverage < 0.75:
                pair_deg = measure_yaw_deg_between(st.before_frame, st.last_frame)
                if pair_deg is not None:
                    st.net_yaw_deg = pair_deg
                    st.yaw_measured_ticks = st.ticks

        verdict, detail = self._evaluate_completion(st, obs)
        ep = self._finalize(obs, verdict, detail)
        return verdict, False, ep

    def _motion_series(
        self, st: ActiveActionState, kind: str, expected: str
    ) -> tuple[list[float] | None, float]:
        """Per-tick progress samples + minimum sustained speed for movement actions.

        Every directional move is reduced to the one physical quantity that means "it moved":
          - forward  -> radial expansion of the scene
          - backward -> radial contraction (negative expansion, sign-flipped)
          - lateral  -> global horizontal/2D scene translation
        Non-movement actions return (None, 0.0) and are not supervised by motion.
        """
        is_forward = kind == "walk_forward" or expected == "forward_motion"
        is_backward = kind == "step_back" or expected == "backward_motion"
        is_strafe = kind in ("strafe_left", "strafe_right") or expected == "lateral_motion"
        if not (is_forward or is_backward or is_strafe):
            return None, 0.0
        floor = self._cfg.min_forward_speed
        if self._cfg.control_mode == "2d":
            return st.trans2d_samples, floor
        if is_forward:
            return st.forward_samples, floor
        if is_backward:
            return [-v for v in st.forward_samples], floor
        # 3D strafing shifts the whole view sideways rather than expanding radially
        return st.trans2d_samples, floor * 0.7

    def _evaluate_completion(
        self, st: ActiveActionState, obs: VisualObservation
    ) -> tuple[ActionVerdict, str]:
        kind = st.action.kind
        expected = st.action.expected_effect
        fp_sim = st.before_obs.fingerprint.similarity(obs.fingerprint)
        peak_delta = max(st.delta_samples) if st.delta_samples else 0.0

        # ---- Translation actions: the safety brake above already cut any stalled hold short ----
        # If the hold ran its full duration without being braked, the character walked (or at
        # least the screen changed) — that is the whole feedback this layer may honestly give.
        series, floor = self._motion_series(st, kind, expected)
        if series is not None:
            sustained = float(np.median(series)) if series else 0.0
            mean_spd = float(np.mean(series)) if series else 0.0
            peak_spd = max(series) if series else 0.0
            detail = f"持续位移={sustained:.2f}(均{mean_spd:.2f}/峰{peak_spd:.2f})"
            if sustained >= floor:
                return "SUCCESS", f"移动完成 {detail}"
            return "BLOCKED", f"位移受阻 {detail}"

        # ---- Turns: whether the view actually changed is all pixels can say.
        # How far it turned, and whether that is enough, is judged by the VLM from BEFORE/NOW
        # itself — never by a pixel-derived angle that may be unmeasurable or wrong.
        if kind in ("turn_left", "turn_right", "back_and_turn_left", "back_and_turn_right", "scan_around"):
            if self._cfg.control_mode == "2d":
                series2 = st.trans2d_samples
                sustained2 = float(np.median(series2)) if series2 else 0.0
                detail2 = f"2D侧移中位速={sustained2:.2f}"
                if sustained2 >= self._cfg.min_forward_speed:
                    return "SUCCESS", f"2D转向/侧移完成({detail2})"
                return "NO_EFFECT", f"2D转向/侧移无变化({detail2})"
            sim_changed = fp_sim < 0.965
            delta_changed = peak_delta >= 0.006
            detail3 = f"sim={fp_sim:.3f} 帧差峰值={peak_delta:.4f}"
            if sim_changed or delta_changed:
                return "SUCCESS", f"转向已执行({detail3})"
            return "NO_EFFECT", f"转向后画面几乎没变({detail3})"

        # ---- UI / key / scene-change interactions: judge by frame delta ----
        if kind in ("click_norm", "right_click_norm", "press_key") or expected in ("ui_change", "scene_change"):
            if peak_delta >= self._cfg.min_ui_change_delta or fp_sim < 0.975:
                return "SUCCESS", f"交互生效(delta={peak_delta:.3f}, sim={fp_sim:.3f})"
            return "NO_EFFECT", f"交互后画面无变化(delta={peak_delta:.3f}, sim={fp_sim:.3f})"

        return "SUCCESS", f"完成({kind})"

    def _finalize(
        self,
        obs: VisualObservation,
        verdict: ActionVerdict,
        detail: str,
    ) -> ActionEpisode:
        st = self._active
        assert st is not None
        self._active = None
        self._episode_seq += 1

        elapsed = max(0.0, obs.ts - st.started_ts)
        stalled_s = max(0.0, obs.ts - st.low_motion_since) if st.low_motion_since is not None else 0.0
        mean_spd = float(np.mean(st.speed_samples)) if st.speed_samples else 0.0
        peak_spd = max(st.speed_samples) if st.speed_samples else 0.0
        peak_delta = max(st.delta_samples) if st.delta_samples else 0.0

        turn_elapsed = (
            max(0.0, obs.ts - st.turn_started_ts) if st.turn_started_ts is not None else 0.0
        )
        return ActionEpisode(
            episode_id=self._episode_seq,
            wall_time=time.time(),
            goal=st.goal,
            subgoal=st.action.subgoal,
            action=st.action,
            before_fp=st.before_obs.fingerprint,
            after_fp=obs.fingerprint,
            verdict=verdict,
            elapsed_s=elapsed,
            peak_visual_speed=peak_spd,
            mean_visual_speed=mean_spd,
            net_yaw_px=st.net_yaw_px,
            frame_delta=peak_delta,
            wall_clip_peak=st.peak_wall_clip,
            stalled_s=stalled_s,
            detail=detail,
            net_yaw_deg=st.net_yaw_deg,
            turn_elapsed_s=turn_elapsed,
            yaw_measured_frac=st.yaw_measured_ticks / max(1, st.ticks),
        )


class RhythmMonitor:
    """Game-agnostic rolling efficiency, search-sweep, and scene-reset anomaly detector.

    Detects the 3 high-level situations where local heuristics cannot proceed and
    the visual brain (Tier 2 VLM) should step in to adjust behavior direction:
      1. `search_miss`: rotated/scanned nearly a full circle (>=220 deg) without
         making forward/interactive progress (e.g. target is upstairs/downstairs).
      2. `rhythm_degraded`: rolling success rate fell below threshold or dropped
         sharply vs baseline, OR repeated failures / sudden visual resets spiked
         (e.g. combat efficiency drop, repeated deaths/respawns, area too dangerous).
      3. Exposes compact telemetry so VLM sees hard rolling numbers instead of guessing.
    """

    def __init__(self, cfg: CoreConfig) -> None:
        self._cfg = cfg
        self._history: list[ActionEpisode] = []
        self._baseline_rate: float = 0.85
        self._baseline_samples: int = 0
        self._cumulative_search_deg: float = 0.0
        self._recent_resets: list[int] = []  # episode_ids where abrupt full-scene reset occurred
        self._last_rhythm_alert_ep: int = -100

    def observe_episode(self, ep: ActionEpisode) -> None:
        self._history.append(ep)
        if len(self._history) > 40:
            self._history = self._history[-40:]

        # Track cumulative in-place search sweep angle (reset once real non-turn progress happens)
        if ep.action.kind in ("turn_left", "turn_right", "scan_around"):
            if ep.verdict == "SUCCESS":
                self._cumulative_search_deg += max(20.0, float(ep.action.angle_deg or 45.0))
        elif ep.verdict == "SUCCESS" and ep.action.kind in (
            "walk_forward",
            "click_norm",
            "right_click_norm",
            "press_key",
        ):
            self._cumulative_search_deg = 0.0

        # Detect abrupt unexpected full-scene reset (e.g. death/respawn/teleport during non-turn action)
        if (
            ep.action.kind not in ("turn_left", "turn_right", "back_and_turn_left", "back_and_turn_right", "scan_around")
            and ep.before_fp.similarity(ep.after_fp) < 0.35
            and ep.verdict in ("BLOCKED", "NO_EFFECT", "INTERRUPTED")
        ):
            self._recent_resets.append(ep.episode_id)
        # Keep only resets within the last 10 episodes
        min_ep_id = ep.episode_id - 10
        self._recent_resets = [eid for eid in self._recent_resets if eid >= min_ep_id]

        # Slowly update healthy baseline success rate (EMA when not degraded)
        succ = 1.0 if ep.verdict == "SUCCESS" else 0.0
        self._baseline_samples += 1
        if self._baseline_samples <= 6:
            self._baseline_rate = 0.70 * self._baseline_rate + 0.30 * succ
        elif succ > 0.5:
            self._baseline_rate = 0.92 * self._baseline_rate + 0.08 * succ

    def mark_intervened(self) -> None:
        """Reset search sweep & space out rhythm re-alerts right after VLM intervenes."""
        self._cumulative_search_deg = 0.0
        if self._history:
            self._last_rhythm_alert_ep = self._history[-1].episode_id

    def snapshot(self) -> RhythmSnapshot:
        w = max(4, self._cfg.rhythm_window)
        recent = self._history[-w:]
        n = len(recent)
        if n == 0:
            return RhythmSnapshot()

        succ = sum(1 for e in recent if e.verdict == "SUCCESS")
        blocks = sum(1 for e in recent if e.verdict == "BLOCKED")
        no_eff = sum(1 for e in recent if e.verdict == "NO_EFFECT")
        rate = succ / n
        avg_s = sum(e.elapsed_s for e in recent) / n
        resets = len(self._recent_resets)
        latest_ep_id = recent[-1].episode_id
        cooldown_ok = (latest_ep_id - self._last_rhythm_alert_ep) >= 3

        anomaly: AnomalyKind = "none"
        reason = ""
        if self._cumulative_search_deg >= self._cfg.search_sweep_deg_threshold:
            anomaly = "search_miss"
            reason = (
                f"已原地环视累计 {self._cumulative_search_deg:.0f}° 仍未发现/推进目标，"
                "可能存在楼层高低差、遮挡或路径错位，请视觉大模型判断方位并给出行动方向"
            )
        elif cooldown_ok and resets >= 2:
            anomaly = "rhythm_degraded"
            reason = f"近期出现 {resets} 次异常画面重置/突发失败（疑似阵亡或强制传送），请视觉大模型重新评估安全路线与策略"
        elif cooldown_ok and n >= w and (
            rate < self._cfg.rhythm_min_success_rate
            or (self._baseline_samples >= w + 2 and (self._baseline_rate - rate) >= self._cfg.rhythm_drop_margin)
            or (blocks + no_eff) >= max(3, w // 2)
        ):
            anomaly = "rhythm_degraded"
            reason = (
                f"行为节奏/效率显著下降（近{n}步成功率{rate * 100:.0f}%，基线{self._baseline_rate * 100:.0f}%，"
                f"受阻{blocks}次/无效{no_eff}次），请视觉大模型介入调整接下来的行为方向"
            )

        return RhythmSnapshot(
            window_episodes=n,
            success_rate=round(rate, 3),
            baseline_success_rate=round(self._baseline_rate, 3),
            recent_blocks=blocks,
            recent_no_effects=no_eff,
            scene_resets=resets,
            cumulative_search_deg=round(self._cumulative_search_deg, 1),
            avg_episode_s=round(avg_s, 3),
            anomaly=anomaly,
            reason=reason,
        )
