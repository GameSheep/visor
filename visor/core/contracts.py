"""Core data contracts for Visor Core v2 (100% pure vision, zero game coupling)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

ControlMode = Literal["3d", "2d", "desktop"]

BehaviorBias = Literal[
    "default",
    "explore_left",
    "explore_right",
    "advance_straight",
    "retreat_and_reroute",
    "interact_target",
    "seek_elevation",
    "cautious_recover",
]

AnomalyKind = Literal[
    "none",
    "stuck_blocked",
    "no_effect",
    "uncertain",
    "spin_loop",
    "search_miss",
    "rhythm_degraded",
]

ActionKind = Literal[
    "walk_forward",
    "step_back",
    "turn_left",
    "turn_right",
    "strafe_left",
    "strafe_right",
    "back_and_turn_left",
    "back_and_turn_right",
    "click_norm",
    "right_click_norm",
    "press_key",
    "scan_around",
    "wait",
    "stop",
    "done",
]

ExpectedEffect = Literal[
    "forward_motion",
    "backward_motion",
    "lateral_motion",
    "turn_left",
    "turn_right",
    "ui_change",
    "scene_change",
    "none",
]

# RUNNING = still executing; UNCERTAIN = pixels cannot prove success or failure -> VLM judges
ActionVerdict = Literal["RUNNING", "SUCCESS", "BLOCKED", "NO_EFFECT", "INTERRUPTED", "UNCERTAIN"]


@dataclass(frozen=True)
class FramePacket:
    """Raw pixel observation from any pure-vision capture source."""

    frame: np.ndarray  # BGR uint8 (H, W, 3)
    ts: float          # monotonic timestamp (seconds)
    seq: int = 0
    source: str = "screen"


@dataclass(frozen=True)
class VisualFingerprint:
    """Resolution- & lighting-tolerant scene signature (JSON-serializable)."""

    vec: tuple[float, ...]  # L2-normalized compact visual feature vector
    dhash: str              # 16-hex-char 64-bit difference hash

    def cosine(self, other: "VisualFingerprint") -> float:
        if len(self.vec) != len(other.vec) or not self.vec:
            return 0.0
        dot = sum(a * b for a, b in zip(self.vec, other.vec))
        return max(-1.0, min(1.0, float(dot)))

    def hamming_sim(self, other: "VisualFingerprint") -> float:
        if len(self.dhash) != len(other.dhash) or not self.dhash:
            return 0.0
        try:
            xor = int(self.dhash, 16) ^ int(other.dhash, 16)
        except ValueError:
            return 0.0
        bits = len(self.dhash) * 4
        return 1.0 - (xor.bit_count() / max(1, bits))

    def similarity(self, other: "VisualFingerprint") -> float:
        """Combined perceptual similarity in [0, 1]."""
        cos = max(0.0, self.cosine(other))
        ham = self.hamming_sim(other)
        return 0.72 * cos + 0.28 * ham

    def to_dict(self) -> dict[str, Any]:
        return {"vec": [round(x, 4) for x in self.vec], "dhash": self.dhash}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VisualFingerprint":
        return cls(
            vec=tuple(float(x) for x in data.get("vec", ())),
            dhash=str(data.get("dhash", "")),
        )


@dataclass(frozen=True)
class MotionMetrics:
    """Pure-vision ego-motion measurements derived solely from consecutive frames."""

    dt_s: float = 0.0
    frame_delta: float = 0.0        # normalized [0..1] pixel change outside HUD
    forward_expansion: float = 0.0  # radial outward optical flow (>0 = moving forward in 3D)
    yaw_shift_px: float = 0.0       # horizontal scene shift in flow pixels (>0 = turned right)
    yaw_deg: float = 0.0            # measured camera yaw in degrees (>0 = turned right, <0 = left)
    yaw_measured: bool = False      # True when background feature rotation was confidently estimated
    trans_2d_px: float = 0.0        # uniform 2D/isometric background shift magnitude
    visual_speed: float = 0.0       # unified pure-vision translation speed proxy
    wall_clip_score: float = 0.0    # [0..1] close-up wall fill / camera pushed against wall
    hud_or_ui_delta: float = 0.0    # pixel change in central/UI area (popup/dialog detection)


@dataclass(frozen=True)
class CorridorMetrics:
    """5-sector pure-vision forward openness (0.0 = open, 1.0 = blocked)."""

    sectors: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)
    center_risk: float = 0.0
    left_risk: float = 0.0
    right_risk: float = 0.0
    open_side: Literal["left", "right", "center", "none"] = "center"
    center_blocked: bool = False
    wall_filled: bool = False


@dataclass(frozen=True)
class VisualObservation:
    """Complete pure-vision state extracted from one frame."""

    seq: int
    ts: float
    width: int
    height: int
    fingerprint: VisualFingerprint
    motion: MotionMetrics
    corridor: CorridorMetrics
    scene_epoch: int = 0

    def summary_text(self) -> str:
        """Only measured physical facts (no heuristic scene guesses that could mislead a brain)."""
        m = self.motion
        yaw_txt = f"{m.yaw_deg:+.1f}°" if m.yaw_measured else "未测出"
        return (
            f"实测位移速度={m.visual_speed:.2f}(3D前扩={m.forward_expansion:+.2f}, "
            f"2D平移={m.trans_2d_px:.2f}px, 帧差={m.frame_delta:.3f}), 实测偏航={yaw_txt}"
        )


@dataclass(frozen=True)
class PrimitiveAction:
    """One bounded, verifiable semantic action primitive."""

    kind: ActionKind
    duration_s: float = 1.0
    angle_deg: float = 0.0
    target_norm: tuple[float, float] | None = None
    key: str | None = None
    expected_effect: ExpectedEffect = "none"
    subgoal: str = ""
    reason: str = ""
    source_tier: Literal[0, 1, 2] = 0
    confidence: float = 1.0

    def signature(self) -> str:
        """Canonical action key used for anti-repeat blacklisting and habit matching."""
        if self.kind in ("turn_left", "turn_right", "back_and_turn_left", "back_and_turn_right"):
            if self.angle_deg > 0:
                bucket = 45 if self.angle_deg < 60 else (90 if self.angle_deg < 120 else 150)
                return f"{self.kind}:{bucket}"
            return f"{self.kind}:{self.duration_s:.1f}s"
        if self.kind in ("click_norm", "right_click_norm") and self.target_norm is not None:
            u = int(round(self.target_norm[0] * 10))
            v = int(round(self.target_norm[1] * 10))
            return f"{self.kind}:{u},{v}"
        if self.kind == "press_key" and self.key:
            return f"press_key:{self.key.upper()}"
        return self.kind

    def short_label(self) -> str:
        """Human-readable one-line description of what this action physically does."""
        if self.kind in ("turn_left", "turn_right"):
            if self.angle_deg > 0:
                return f"{self.kind}({self.angle_deg:.0f}°)"
            return f"{self.kind} 按住{self.duration_s:.1f}s"
        if self.kind in ("back_and_turn_left", "back_and_turn_right"):
            return f"{self.kind}({self.angle_deg:.0f}°)"
        if self.kind == "press_key":
            return f"press_key {self.key or '?'}"
        if self.kind in ("click_norm", "right_click_norm"):
            u, v = self.target_norm or (0.0, 0.0)
            return f"{self.kind}[{u:.2f},{v:.2f}]"
        if self.kind == "wait":
            return f"wait {self.duration_s:.1f}s"
        return f"{self.kind} {self.duration_s:.1f}s"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "duration_s": round(self.duration_s, 3),
            "angle_deg": round(self.angle_deg, 1),
            "target_norm": list(self.target_norm) if self.target_norm else None,
            "key": self.key,
            "expected_effect": self.expected_effect,
            "subgoal": self.subgoal,
            "reason": self.reason,
            "source_tier": self.source_tier,
            "confidence": round(self.confidence, 3),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PrimitiveAction":
        def _f(val: Any, default: float) -> float:
            if val is None:
                return default
            try:
                v = float(val)
                return v if v == v else default
            except (TypeError, ValueError):
                return default

        tn = data.get("target_norm")
        target = None
        if isinstance(tn, (list, tuple)) and len(tn) == 2:
            try:
                target = (float(tn[0]), float(tn[1]))
            except (TypeError, ValueError):
                target = None
        return cls(
            kind=data.get("kind", "wait") or "wait",
            duration_s=_f(data.get("duration_s"), 1.0),
            angle_deg=_f(data.get("angle_deg"), 0.0),
            target_norm=target,
            key=data.get("key"),
            expected_effect=data.get("expected_effect", "none") or "none",
            subgoal=str(data.get("subgoal") or ""),
            reason=str(data.get("reason") or ""),
            source_tier=int(_f(data.get("source_tier"), 0.0)),  # type: ignore[arg-type]
            confidence=_f(data.get("confidence"), 0.8),
        )


@dataclass(frozen=True)
class StrategyDirective:
    """High-level VLM/Playbook behavioral directive & optional multi-step plan.

    Allows the model to inject NOT just one command, but an ongoing behavior
    direction (`behavior_bias`, `subgoal`), an ordered short plan (`plan_steps`),
    and a reusable `learned_rule` that the local kernel cooperates with and
    consolidates into a 1-shot Playbook after verification.
    """

    diagnosis: str = ""
    subgoal: str = ""
    behavior_bias: BehaviorBias = "default"
    plan_steps: tuple[PrimitiveAction, ...] = ()
    learned_rule: str = ""
    stop_condition: str = ""
    ttl_steps: int = 4
    source_tier: Literal[0, 1, 2] = 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "diagnosis": self.diagnosis[:160],
            "subgoal": self.subgoal[:100],
            "behavior_bias": self.behavior_bias,
            "plan_steps": [s.to_dict() for s in self.plan_steps],
            "learned_rule": self.learned_rule[:160],
            "stop_condition": self.stop_condition[:100],
            "ttl_steps": int(self.ttl_steps),
            "source_tier": int(self.source_tier),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StrategyDirective":
        valid_biases = {
            "default",
            "explore_left",
            "explore_right",
            "advance_straight",
            "retreat_and_reroute",
            "interact_target",
            "seek_elevation",
            "cautious_recover",
        }
        bias_raw = str(data.get("behavior_bias") or "default").strip().lower()
        bias: BehaviorBias = bias_raw if bias_raw in valid_biases else "default"  # type: ignore[assignment]
        raw_steps = data.get("plan_steps") or []
        steps = tuple(PrimitiveAction.from_dict(x) for x in raw_steps if isinstance(x, dict))
        try:
            ttl = max(1, min(12, int(data.get("ttl_steps", 4) or 4)))
        except (TypeError, ValueError):
            ttl = 4
        try:
            stier = int(data.get("source_tier", 2) or 2)
        except (TypeError, ValueError):
            stier = 2
        return cls(
            diagnosis=str(data.get("diagnosis") or ""),
            subgoal=str(data.get("subgoal") or ""),
            behavior_bias=bias,
            plan_steps=steps,
            learned_rule=str(data.get("learned_rule") or ""),
            stop_condition=str(data.get("stop_condition") or ""),
            ttl_steps=ttl,
            source_tier=stier if stier in (0, 1, 2) else 2,  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class RhythmSnapshot:
    """Rolling pure-vision behavioral efficiency & anomaly telemetry."""

    window_episodes: int = 0
    success_rate: float = 1.0
    baseline_success_rate: float = 1.0
    recent_blocks: int = 0
    recent_no_effects: int = 0
    scene_resets: int = 0
    cumulative_search_deg: float = 0.0
    avg_episode_s: float = 0.0
    anomaly: AnomalyKind = "none"
    reason: str = ""

    def summary_text(self) -> str:
        return (
            f"近期节奏(近{self.window_episodes}步): 成功率={self.success_rate * 100:.0f}%"
            f"(基线{self.baseline_success_rate * 100:.0f}%), 受阻={self.recent_blocks}, "
            f"无效={self.recent_no_effects}, 异常重置={self.scene_resets}, "
            f"累计环视={self.cumulative_search_deg:.0f}°, 均耗时={self.avg_episode_s:.2f}s"
        )


@dataclass
class TierDecision:
    """Output of one cognitive tier before execution."""

    tier: Literal[0, 1, 2]
    action: PrimitiveAction | None
    escalate: bool = False
    reason: str = ""
    latency_ms: float = 0.0
    directive: StrategyDirective | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ActionEpisode:
    """Verified ground-truth record of one executed action."""

    episode_id: int
    wall_time: float
    goal: str
    subgoal: str
    action: PrimitiveAction
    before_fp: VisualFingerprint
    after_fp: VisualFingerprint
    verdict: ActionVerdict
    elapsed_s: float
    peak_visual_speed: float
    mean_visual_speed: float
    net_yaw_px: float
    frame_delta: float
    wall_clip_peak: float
    stalled_s: float = 0.0
    detail: str = ""
    net_yaw_deg: float = 0.0      # measured total rotation of the action (degrees, >0 = right)
    turn_elapsed_s: float = 0.0   # how long the turn key was actually held (for rate calibration)
    yaw_measured_frac: float = 0.0  # fraction of ticks where rotation was confidently measured

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "wall_time": round(self.wall_time, 3),
            "goal": self.goal,
            "subgoal": self.subgoal,
            "action": self.action.to_dict(),
            "action_sig": self.action.signature(),
            "verdict": self.verdict,
            "elapsed_s": round(self.elapsed_s, 3),
            "peak_visual_speed": round(self.peak_visual_speed, 3),
            "mean_visual_speed": round(self.mean_visual_speed, 3),
            "net_yaw_px": round(self.net_yaw_px, 2),
            "net_yaw_deg": round(self.net_yaw_deg, 2),
            "turn_elapsed_s": round(self.turn_elapsed_s, 3),
            "yaw_measured_frac": round(self.yaw_measured_frac, 3),
            "frame_delta": round(self.frame_delta, 4),
            "wall_clip_peak": round(self.wall_clip_peak, 3),
            "stalled_s": round(self.stalled_s, 3),
            "detail": self.detail,
        }


@dataclass
class CoreConfig:
    """Configuration for Visor Core v2 — strictly game-agnostic."""

    goal: str = "探索并推进当前目标，避免撞墙"
    control_mode: ControlMode = "3d"
    tick_interval_s: float = 0.10

    # Pure-vision motion & unbypassable stall reflex thresholds
    stall_check_s: float = 0.50            # Cut forward movement if stalled this long!
    min_forward_speed: float = 0.32        # Minimum pure-vision visual_speed to confirm motion
    min_turn_yaw_px: float = 1.6           # Legacy flow-pixel threshold (kept for compatibility)
    min_turn_yaw_deg: float = 8.0          # Minimum measured scene rotation (deg) to confirm a turn
    min_ui_change_delta: float = 0.018     # Minimum pixel delta to confirm click/key UI change
    wall_clip_threshold: float = 0.78      # Camera pushed right into flat wall
    center_block_threshold: float = 0.68   # OpenCV 5-sector center wall risk

    # Turning mechanics: mouse drag (preferred for 3D) or keyboard arrows
    use_mouse_turn: bool = True
    mouse_px_per_deg: float = 3.2
    key_turn_deg_per_s: float = 165.0

    # Tier 0 verified habit recall thresholds (calibrated on real 3D/2D video distributions:
    # same-spot sim ~0.83-0.99 vs different-scene sim ~0.16-0.23)
    habit_recall_sim: float = 0.80
    habit_min_wins: int = 2
    habit_min_win_rate: float = 0.70
    failure_sim: float = 0.88
    playbook_recall_sim: float = 0.84        # One-shot VLM Playbook scene match threshold
    playbook_cooldown_s: float = 8.0         # Anti-loop cooldown between same-playbook replays

    # Rolling rhythm / efficiency / search-miss anomaly detector (pure vision)
    rhythm_window: int = 6                   # Rolling episodes window for efficiency drift
    rhythm_min_success_rate: float = 0.50    # Escalate to VLM when rolling success drops below this
    rhythm_drop_margin: float = 0.28         # Escalate when rolling rate drops >28% below baseline
    search_sweep_deg_threshold: float = 220.0  # Full-circle scan without target -> ask VLM!

    # Tier 1: Local 0.8B calibrated decision server (http://127.0.0.1:8787)
    local_decider_enabled: bool = True
    local_decider_url: str = "http://127.0.0.1:8787"
    local_decider_model: str = "chinese-decision-0.8b"
    local_decider_timeout_s: float = 2.0
    local_decider_min_conf: float = 0.58
    local_decider_min_margin: float = 0.22

    # Tier 2: Cloud multimodal VLM (DeepSeek Flash / OpenAI-compatible)
    # Generous cadence & quota so the visual brain steps in immediately whenever stuck/looping
    vlm_enabled: bool = True
    vlm_base_url: str = ""
    vlm_api_key: str = ""
    vlm_model: str = ""
    vlm_timeout_s: float = 14.0
    vlm_min_interval_s: float = 0.45
    vlm_max_calls_per_min: int = 60
    vlm_reground_every_steps: int = 4        # Force visual VLM check after N local Tier0/1 steps
    vlm_stale_sim_threshold: float = 0.72    # Drop async VLM reply if view changed drastically
    # Multi-frame timeline input: recent sampled frames T0..NOW with action/time captions
    vlm_timeline_enabled: bool = True
    vlm_timeline_max_frames: int = 6         # 1/2/3/4/6 tiles (full grids only)
    vlm_timeline_sample_s: float = 0.45      # sample one frame per N seconds while acting

    # Persistence
    memory_path: str = "profiles/visor-core/memory.json"
    run_log_dir: str = "logs/core_runs"
    save_interval_s: float = 20.0
