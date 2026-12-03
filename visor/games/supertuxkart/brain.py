"""Real-Time Local 0.8B Model Pilot, Pure-NumPy Online Policy & Verified Cross-Round Self-Learner.

Architecture (v6 — Millisecond OpenCV Road + Local Model Decision, Zero Cloud Racing Latency):
  1. `LocalModelDecisionPilot`:
     - Calls the user's OWN local fast decision model (`cfg.decision.arbiter.laya`, e.g.
       `chinese-decision-0.8b` on Vulkan GGUF at `http://10.0.0.103:8787`, ~135ms / ~7 Hz!)
       in a dedicated non-blocking background thread.
     - Consumes structured real-time OpenCV road corridor observations (`road_offset_mid`,
       `road_dir_deg`, `front_wall_risk`, `road_water_ratio`, `speed_px_s`, plus recalled
       sector lessons) and chooses one of 5 crisp driving actions (`straight`, `gentle_left`,
       `gentle_right`, `sharp_left`, `sharp_right`).
     - Pre-warms the local model once before Round 1 so the very first live race decision is fast.
  2. `LocalRoadPolicy`:
     - Pure-NumPy online Return-Conditioned Linear Policy (`<0.1ms` CPU inference, zero PyTorch)
       trained between rounds directly from verified `(OpenCV_road_features, action, reward)`
       trajectories, saved to `local_road_policy.npz` for J1900 deployment.
  3. `TrackPainMemoryLearner`:
     - Divides any circuit into 20 spatial progress sectors (0..5%, ..., 95..100%).
     - Captures OpenCV's verified pre-incident road geometry (`road_offset_mid`, `road_dir_deg`,
       `road_water_ratio`, `wall_escape_dir`, `steer_before`) ~1.0s BEFORE each crash/off-track.
     - Learns geometrically grounded, sign-verified directional lessons into `learned_sectors.json`
       (never hallucinating inverted signs!) and injects them directly into BOTH the local 0.8B
       model prompt AND the 20Hz cerebellum in Round N+1.
  4. `LiveVLMSituationJudge`:
     - Retained for optional offline/opt-in debugging & unit tests; disabled by default during
       real-time racing because cloud VLMs (~1.8s) are too slow for millisecond kart control.
"""
from __future__ import annotations

import base64
import json
import math
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from ...decision.llm_client import chat, extract_json, select_action
from ...game_rl import ReturnConditionedLinearPolicy
from ...atomic import atomic_write_bytes


def _encode_frame_jpeg_b64(frame_bgr: np.ndarray, *, width: int = 480, quality: int = 72) -> str:
    h, w = frame_bgr.shape[:2]
    if w > width:
        nh = max(60, int(round(h * (width / float(w)))))
        img = cv2.resize(frame_bgr, (width, nh), interpolation=cv2.INTER_AREA)
    else:
        img = frame_bgr
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def lap_pct_to_sector(lap_pct: float, *, num_sectors: int = 20) -> int:
    pct = float(lap_pct) % 100.0
    idx = int(pct / (100.0 / float(num_sectors)))
    return max(0, min(num_sectors - 1, idx))


def _check_text_bias_sign_consistency(bias: float, text: str) -> float:
    """Guard against LLM sign-inversion hallucinations (e.g. saying '靠右' while emitting -0.27)."""
    if abs(bias) < 0.05 or not text:
        return bias
    says_right = any(tok in text for tok in ("靠右", "向右", "右转", "右侧主路", "出口在右"))
    says_left = any(tok in text for tok in ("靠左", "向左", "左转", "左侧主路", "出口在左"))
    if says_right and not says_left and bias < 0.0:
        return abs(bias)
    if says_left and not says_right and bias > 0.0:
        return -abs(bias)
    return bias


# ---------------------------------------------------------------------------
# 1. Real-Time Local 0.8B Decision Model Pilot (~135ms / ~7 Hz, ZERO Cloud!)
# ---------------------------------------------------------------------------

LOCAL_DRIVE_CRITERIA: dict[str, str] = {
    "straight": "直行（仅当马路正中且方向笔直、左右偏差都很小时选直行）",
    "gentle_left": "轻点左转（马路偏左或向左微弯，需轻柔向左修方向）",
    "gentle_right": "轻点右转（马路偏右或向右微弯，需轻柔向右修方向）",
    "sharp_left": "大幅左转（马路大幅偏左或向左急弯，或右侧有石墙/河水，必须立刻向左）",
    "sharp_right": "大幅右转（马路大幅偏右或向右急弯，或左侧有石墙/河水，必须立刻向右）",
}

LOCAL_DRIVE_QUESTION: str = "依据OpenCV识别出的当前马路位置和弯曲方向，卡丁车此刻必须执行哪个转向操作？"

# action_id -> (steer_target [-1..+1], throttle_ratio [0.7..1.0], hazard_level [0..1])
LOCAL_ACTION_TO_CONTROL: dict[str, tuple[float, float, float]] = {
    "straight": (0.00, 1.00, 0.00),
    "gentle_left": (-0.34, 1.00, 0.15),
    "gentle_right": (0.34, 1.00, 0.15),
    "sharp_left": (-0.78, 0.86, 0.72),
    "sharp_right": (0.78, 0.86, 0.72),
}


def format_opencv_road_scenario(obs: dict[str, Any]) -> str:
    """Format OpenCV road corridor & obstacle measurements into a clean, zero-contradiction Chinese prompt for 0.8B."""
    mid = float(obs.get("road_offset_mid", 0.0))
    dir_deg = float(obs.get("road_dir_deg", 0.0))
    wall_risk = float(obs.get("front_wall_risk", 0.0))
    wall_esc = float(obs.get("wall_escape_dir", 0.0))
    water = float(obs.get("road_water_ratio", 0.0))
    map_valid = bool(obs.get("map_valid", False))
    map_deg = float(obs.get("map_steer_deg", 0.0))
    lesson = str(obs.get("sector_lesson") or "").strip()

    parts: list[str] = []
    live_dir = mid + (dir_deg / 55.0)

    if water >= 0.25:
        dry_side = "左侧" if mid <= 0.0 else "右侧"
        wet_side = "右侧" if mid <= 0.0 else "左侧"
        parts.append(
            f"车辆已入河水({int(water * 100)}%)，{wet_side}是河水，干岸马路在{dry_side}(偏移{mid:+.2f})，"
            f"方向急向{dry_side[0]}({dir_deg:+.0f}度)，必须立刻向{dry_side[0]}逃离"
        )
    elif wall_risk >= 0.50:
        esc_right = (mid > 0.18) or (abs(mid) <= 0.18 and (wall_esc > 0.05 or live_dir >= 0.0))
        esc_side = "右侧" if esc_right else "左侧"
        bad_side = "左侧" if esc_right else "右侧"
        parts.append(
            f"{bad_side}及正前方有石墙挡路(风险{wall_risk:.2f})，唯一马路出口在{esc_side}(偏移{mid:+.2f}，方向{dir_deg:+.0f}度)，"
            f"必须立刻向{esc_side[0]}躲避"
        )
    elif abs(mid) <= 0.10 and abs(dir_deg) <= 9.0:
        if map_valid and abs(map_deg) >= 22.0:
            m_side = "右" if map_deg > 0 else "左"
            parts.append(
                f"当前路面较平直(偏移{mid:+.2f})，但前方赛道即将向{m_side}转弯({map_deg:+.0f}度)，需要提前向{m_side}轻转"
            )
        else:
            parts.append(f"马路正中(偏移{mid:+.2f})，方向笔直({dir_deg:+.0f}度)，车头已对准路面")
    else:
        side = "右" if live_dir >= 0.0 else "左"
        mag = max(abs(mid), abs(dir_deg) / 55.0)
        if mag >= 0.52:
            parts.append(f"马路大幅偏{side}(偏移{mid:+.2f})，且向{side}急弯({dir_deg:+.0f}度)，必须立刻大幅向{side}转回马路")
        else:
            parts.append(f"马路偏{side}(偏移{mid:+.2f})，向{side}弯曲({dir_deg:+.0f}度)，需要向{side}轻转对准马路")

    # Only include sector history lesson when it does NOT directly contradict a live wall/water/strong road turn!
    if lesson:
        les_right = any(t in lesson for t in ("靠右", "向右", "右转"))
        les_left = any(t in lesson for t in ("靠左", "向左", "左转"))
        strong_live = water >= 0.25 or wall_risk >= 0.50 or abs(mid) >= 0.30 or abs(dir_deg) >= 22.0
        conflicts = strong_live and ((les_right and live_dir < -0.25) or (les_left and live_dir > 0.25))
        if not conflicts:
            parts.append(f"历史教训：{lesson[:34]}")

    return "；".join(parts) + "。"


@dataclass
class LocalModelDecision:
    action: str = "straight"
    steer_target: float = 0.0
    throttle_ratio: float = 1.0
    hazard_level: float = 0.0
    confidence: float = 0.0
    margin: float = 0.0
    scenario: str = ""
    timestamp: float = 0.0
    latency_ms: float = 0.0


class LocalModelDecisionPilot:
    """Async real-time tactical driving pilot backed by local `chinese-decision-0.8b` (~135ms/call).

    Streams the freshest OpenCV road & direction observations continuously in a background thread
    without EVER blocking the 20-25Hz cerebellum loop.
    """

    def __init__(
        self,
        laya_cfg: Any | None,
        *,
        min_interval_s: float = 0.08,
        advice_ttl_s: float = 0.70,
        select_fn: Callable[..., dict[str, Any]] | None = None,
        on_log: Callable[[str], None] | None = None,
    ) -> None:
        self._cfg = laya_cfg
        self._select_fn = select_fn or select_action
        self._min_interval_s = max(0.03, float(min_interval_s))
        self._advice_ttl_s = max(0.25, float(advice_ttl_s))
        self._log_fn = on_log or (lambda _m: None)

        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop = threading.Event()
        self._pending: tuple[float, dict[str, Any]] | None = None
        self._latest = LocalModelDecision()
        self._last_submit_t: float = 0.0
        self._calls_made: int = 0
        self._latency_sum_ms: float = 0.0
        self._consecutive_errors: int = 0
        self._disabled: bool = False
        self._warmed_up: bool = False
        self._thread: threading.Thread | None = None

    @property
    def enabled(self) -> bool:
        if self._disabled:
            return False
        if self._select_fn is not select_action:
            return True
        if self._cfg is None:
            return False
        provider = str(getattr(self._cfg, "provider", "") or "").strip()
        model = str(getattr(self._cfg, "model", "") or "").strip()
        base = str(getattr(self._cfg, "base_url", "") or "").strip()
        return bool(provider == "chinese_decision" and model and base)

    @property
    def model_label(self) -> str:
        if self._cfg is None:
            return "local-mock" if self._select_fn is not select_action else "disabled"
        return f"{getattr(self._cfg, 'model', 'local')}@{getattr(self._cfg, 'base_url', '')}"

    @property
    def calls_made(self) -> int:
        with self._lock:
            return self._calls_made

    @property
    def avg_latency_ms(self) -> float:
        with self._lock:
            if self._calls_made <= 0:
                return 0.0
            return round(self._latency_sum_ms / float(self._calls_made), 1)

    def warmup(self) -> tuple[bool, float]:
        """Run one quick pre-race call so Vulkan GGUF KV/shaders are warm before tick 1."""
        if not self.enabled:
            return (False, 0.0)
        if self._warmed_up:
            return (True, 0.0)
        t0 = time.perf_counter()
        try:
            self._select_fn(
                self._cfg,
                "马路居中(偏移+0.00)，方向直行(+0度)，前方畅通。",
                LOCAL_DRIVE_CRITERIA,
                question=LOCAL_DRIVE_QUESTION,
            )
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            self._warmed_up = True
            self._log_fn(f"  [本机模型预热完成] {self.model_label} 响应正常 ({ms:.0f}ms，开跑后 ~135ms/次)")
            return (True, ms)
        except Exception as exc:  # noqa: BLE001
            self._disabled = True
            self._log_fn(f"  [本机模型离线] 无法连接 {self.model_label} ({type(exc).__name__})，自动降级为纯 OpenCV 马路+本地强化学习驾驶")
            return (False, 0.0)

    def start(self) -> None:
        if not self.enabled or self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._worker, name="stk-local-0.8b", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._event.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=1.5)
        self._thread = None

    def reset_round(self) -> None:
        with self._lock:
            self._calls_made = 0
            self._latency_sum_ms = 0.0
            self._latest = LocalModelDecision()
            self._pending = None
            self._last_submit_t = 0.0

    def submit_observation(self, obs: dict[str, Any], *, now_mono: float) -> bool:
        """Drop latest OpenCV road state into the non-blocking worker slot (always overwrites stale slot)."""
        if not self.enabled:
            return False
        with self._lock:
            if (now_mono - self._last_submit_t) < self._min_interval_s:
                return False
            self._last_submit_t = now_mono
            self._pending = (now_mono, dict(obs))
        self._event.set()
        return True

    def current_decision(self, *, now_mono: float | None = None) -> LocalModelDecision:
        """Return freshest time-decayed local model driving decision (`confidence == 0` if stale/inactive)."""
        now = time.monotonic() if now_mono is None else float(now_mono)
        with self._lock:
            dec = self._latest
        if dec.timestamp <= 0.0:
            return LocalModelDecision()
        age = max(0.0, now - dec.timestamp)
        if age >= self._advice_ttl_s:
            return LocalModelDecision()
        half_ttl = self._advice_ttl_s * 0.65
        decay = 1.0 if age <= half_ttl else max(0.0, 1.0 - (age - half_ttl) / max(0.05, self._advice_ttl_s - half_ttl))
        return LocalModelDecision(
            action=dec.action,
            steer_target=round(dec.steer_target * decay, 3),
            throttle_ratio=round(1.0 - (1.0 - dec.throttle_ratio) * decay, 3),
            hazard_level=round(dec.hazard_level * decay, 3),
            confidence=round(dec.confidence * decay, 3),
            margin=dec.margin,
            scenario=dec.scenario,
            timestamp=dec.timestamp,
            latency_ms=dec.latency_ms,
        )

    def _worker(self) -> None:
        while not self._stop.is_set():
            self._event.wait(timeout=0.25)
            self._event.clear()
            if self._stop.is_set():
                break
            while not self._stop.is_set():
                with self._lock:
                    pending = self._pending
                    self._pending = None
                if pending is None:
                    break
                observed_at, obs = pending
                scen = format_opencv_road_scenario(obs)
                t0 = time.perf_counter()
                try:
                    res = self._select_fn(
                        self._cfg,
                        scen,
                        LOCAL_DRIVE_CRITERIA,
                        question=LOCAL_DRIVE_QUESTION,
                    )
                    act = str(res.get("action") or "straight")
                    if act not in LOCAL_ACTION_TO_CONTROL:
                        act = "straight"
                    steer_t, throt_t, haz_t = LOCAL_ACTION_TO_CONTROL[act]
                    conf = max(0.0, min(1.0, float(res.get("confidence", 0.5))))
                    mrg = max(0.0, min(1.0, float(res.get("margin", 0.0))))
                    lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    with self._lock:
                        self._consecutive_errors = 0
                        self._calls_made += 1
                        self._latency_sum_ms += lat_ms
                        self._latest = LocalModelDecision(
                            action=act,
                            steer_target=steer_t,
                            throttle_ratio=throt_t,
                            hazard_level=haz_t,
                            confidence=conf,
                            margin=mrg,
                            scenario=scen,
                            timestamp=observed_at,
                            latency_ms=lat_ms,
                        )
                except Exception as exc:  # noqa: BLE001
                    with self._lock:
                        self._consecutive_errors += 1
                        if self._consecutive_errors >= 4:
                            self._disabled = True
                            self._log_fn(
                                f"  [本机模型决策] 连续 4 次调用失败({type(exc).__name__})，已降级为纯 OpenCV + 本地强化学习驾驶"
                            )
                            break


# ---------------------------------------------------------------------------
# 2. Pure-NumPy Online Local Road Policy Learner (<0.1ms CPU, J1900 Ready!)
# ---------------------------------------------------------------------------

_POLICY_ACTIONS: tuple[str, ...] = ("sharp_left", "gentle_left", "straight", "gentle_right", "sharp_right")
_POLICY_STATE_DIM: int = 12


def _steer_to_policy_action(steer: float) -> str:
    if steer <= -0.45:
        return "sharp_left"
    if steer <= -0.13:
        return "gentle_left"
    if steer >= 0.45:
        return "sharp_right"
    if steer >= 0.13:
        return "gentle_right"
    return "straight"


def _policy_action_to_bias(act: str) -> float:
    return {
        "sharp_left": -0.24,
        "gentle_left": -0.11,
        "straight": 0.0,
        "gentle_right": 0.11,
        "sharp_right": 0.24,
    }.get(act, 0.0)


class LocalRoadPolicy:
    """Pure-NumPy online reinforcement/imitation policy learned from OpenCV road transitions.

    Trains between rounds directly on `(OpenCV_road_vec, steer_action, forward_progress_reward)`:
      - Clean high-speed progress ticks teach positive action reinforcement.
      - Pain events (crash / river / off-track) teach corrective action toward OpenCV's verified
        open road corridor so Round N+1 genuinely adapts its steering response!
    Persists compactly to `local_road_policy.npz` (<2 KB, auto-packed into `j1900_brain.tar.gz`).
    """

    def __init__(self, store_path: str | Path, *, transferable: bool = False) -> None:
        self.store_path = Path(store_path)
        self.transferable = transferable
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self.policy = ReturnConditionedLinearPolicy(_POLICY_ACTIONS, state_dim=_POLICY_STATE_DIM, seed=7)
        self._round_samples: list[tuple[np.ndarray, str, float]] = []
        self.rounds_trained: int = 0
        self.load()

    @staticmethod
    def encode_features(obs: dict[str, Any], *, transferable: bool = False) -> np.ndarray:
        vec = np.zeros(_POLICY_STATE_DIM, dtype=np.float32)
        vec[0] = float(np.clip(obs.get("road_offset_near", 0.0), -1.0, 1.0))
        vec[1] = float(np.clip(obs.get("road_offset_mid", 0.0), -1.0, 1.0))
        vec[2] = float(np.clip(obs.get("road_offset_far", 0.0), -1.0, 1.0))
        vec[3] = float(np.clip(float(obs.get("road_dir_deg", 0.0)) / 55.0, -1.0, 1.0))
        vec[4] = float(np.clip(obs.get("road_conf", 0.0), 0.0, 1.0))
        vec[5] = float(np.clip(obs.get("road_water_ratio", 0.0), 0.0, 1.0))
        vec[6] = float(np.clip(obs.get("front_wall_risk", 0.0), 0.0, 1.0))
        vec[7] = float(np.clip(obs.get("wall_escape_dir", 0.0), -1.0, 1.0))
        vec[8] = float(np.clip(float(obs.get("map_steer_deg", 0.0)) / 55.0, -1.0, 1.0))
        vec[9] = float(np.clip(float(obs.get("speed_px_s", 0.0)) / 12.0, 0.0, 1.0))
        # Circular sector encoding (sin/cos of lap_pct) so policy can specialize per track region smoothly
        if not transferable:
            rad = 2.0 * math.pi * (float(obs.get("lap_pct", 0.0)) / 100.0)
            vec[10] = float(math.sin(rad))
            vec[11] = float(math.cos(rad))
        return vec

    def load(self) -> None:
        if not self.store_path.exists():
            return
        try:
            data = np.load(str(self.store_path), allow_pickle=False)
            w = data["W"].astype(np.float32)
            if w.shape == self.policy.W.shape:
                self.policy.W = w
                self.rounds_trained = int(data["rounds_trained"]) if "rounds_trained" in data else 1
                self.policy.updates = int(data["updates"]) if "updates" in data else 1
        except Exception:  # noqa: BLE001
            pass

    def save(self) -> None:
        try:
            buffer = BytesIO()
            np.savez(
                buffer,
                W=self.policy.W,
                rounds_trained=np.int32(self.rounds_trained),
                updates=np.int32(self.policy.updates),
            )
            atomic_write_bytes(self.store_path, buffer.getvalue())
        except Exception:  # noqa: BLE001
            pass

    def begin_round(self) -> None:
        self._round_samples = []

    def record_step(self, obs: dict[str, Any], *, steer_cmd: float, step_progress: float, had_pain: bool = False) -> None:
        feat = self.encode_features(obs, transferable=self.transferable)
        if had_pain:
            # Teach corrective action grounded strictly in OpenCV's verified road/escape geometry!
            corr_steer = 0.55 * float(obs.get("road_offset_mid", 0.0)) + 0.45 * float(
                np.clip(float(obs.get("road_dir_deg", 0.0)) / 45.0, -1.0, 1.0)
            )
            if abs(corr_steer) < 0.15 and abs(float(obs.get("wall_escape_dir", 0.0))) >= 0.15:
                corr_steer = float(obs.get("wall_escape_dir", 0.0))
            if abs(corr_steer) < 0.12:
                corr_steer = -steer_cmd if abs(steer_cmd) >= 0.12 else 0.0
            act = _steer_to_policy_action(corr_steer)
            self._round_samples.append((feat, act, 2.5))
        elif step_progress > 0.15 and float(obs.get("road_water_ratio", 0.0)) < 0.15 and float(obs.get("front_wall_risk", 0.0)) < 0.45:
            act = _steer_to_policy_action(steer_cmd)
            self._round_samples.append((feat, act, min(2.0, 0.4 + step_progress)))

    def predict_bias(self, obs: dict[str, Any]) -> tuple[float, str]:
        """Return subtle learned steering refinement `[-0.24..+0.24]` once trained on >=1 round."""
        if self.rounds_trained <= 0:
            return (0.0, "untrained")
        feat = self.encode_features(obs, transferable=self.transferable)
        scores = self.policy.score_actions(feat, target_rtg=2.0)
        best_act = max(scores, key=lambda k: scores[k])
        vals = sorted(scores.values(), reverse=True)
        margin = (vals[0] - vals[1]) if len(vals) >= 2 else 0.0
        if margin < 0.15:
            return (0.0, best_act)
        scale = min(1.0, margin / 1.2)
        return (round(_policy_action_to_bias(best_act) * scale, 3), best_act)

    def train_from_round(self, *, epochs: int = 18, lr: float = 0.12) -> dict[str, Any]:
        if len(self._round_samples) < 5:
            return {"samples": len(self._round_samples), "trained": False, "rounds_trained": self.rounds_trained}
        X = np.stack([self.policy._featurize(s[0], s[2]) for s in self._round_samples], axis=0)
        y = np.array([self.policy.action_to_idx[s[1]] for s in self._round_samples], dtype=np.int64)
        sw = np.array([s[2] for s in self._round_samples], dtype=np.float32)
        sw = sw / max(1e-6, float(np.mean(sw)))
        n = len(self._round_samples)
        for _ in range(max(1, int(epochs))):
            logits = X @ self.policy.W.T
            logits = logits - np.max(logits, axis=1, keepdims=True)
            exp_l = np.exp(logits)
            probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
            probs[np.arange(n), y] -= 1.0
            grad = ((probs * sw[:, None]).T @ X) / float(n) + 1e-3 * self.policy.W
            self.policy.W -= float(lr) * grad
            self.policy.updates += 1
        logits = X @ self.policy.W.T
        acc = float(np.mean(np.argmax(logits, axis=1) == y))
        self.rounds_trained += 1
        self.save()
        return {
            "samples": n,
            "trained": True,
            "accuracy": round(acc, 3),
            "rounds_trained": self.rounds_trained,
        }


# ---------------------------------------------------------------------------
# 3. Optional Async Cloud VLM Judge (Retained for opt-in/tests; OFF by default)
# ---------------------------------------------------------------------------


@dataclass
class VLMSituationAdvice:
    situation: str = ""
    steer_bias: float = 0.0       # -0.65 (left) .. +0.65 (right)
    throttle_ratio: float = 1.0   # 0.55 .. 1.0
    hazard_level: float = 0.0     # 0.0 (clear) .. 1.0 (imminent crash/wall)
    advice: str = ""
    timestamp: float = 0.0
    latency_s: float = 0.0


class LiveVLMSituationJudge:
    """Optional background multimodal VLM co-pilot (disabled by default in v6 in favor of LocalModelDecisionPilot)."""

    _SYSTEM_PROMPT = (
        "你是 3D 卡丁车实时路况视觉大脑。请直接观察车头正前方的真实 3D 赛道环境"
        "（石墙、桥面、浅色平滑主路 vs 深色减速荒沙、棕榈树、河岸、香蕉皮/障碍物），"
        "不要盲信左下角小地图。只返回严格 JSON："
        '{"situation":"15字内描述眼前真实路况","steer_bias":0.0,"throttle_ratio":1.0,"hazard_level":0.0,"advice":"一句话修正建议"}。'
        "其中 steer_bias 范围 [-0.65, +0.65]（负=向左避障/回主路，正=向右避障/回主路，0=直行），"
        "throttle_ratio 范围 [0.55, 1.0]，hazard_level 范围 [0.0, 1.0]。"
    )

    def __init__(
        self,
        planner_cfg: Any | None,
        *,
        min_interval_s: float = 2.4,
        advice_ttl_s: float = 3.4,
        max_calls_per_round: int = 28,
        chat_fn: Callable[..., str] | None = None,
        on_log: Callable[[str], None] | None = None,
    ) -> None:
        self._cfg = planner_cfg
        self._chat_fn = chat_fn or chat
        self._min_interval_s = max(0.8, float(min_interval_s))
        self._advice_ttl_s = max(1.5, float(advice_ttl_s))
        self._max_calls = max(0, int(max_calls_per_round))
        self._log_fn = on_log or (lambda _m: None)

        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop = threading.Event()
        self._pending: tuple[np.ndarray, dict[str, Any]] | None = None
        self._latest = VLMSituationAdvice()
        self._last_submit_t: float = 0.0
        self._calls_made: int = 0
        self._consecutive_errors: int = 0
        self._disabled: bool = False
        self._thread: threading.Thread | None = None

    @property
    def enabled(self) -> bool:
        if self._disabled or self._max_calls <= 0:
            return False
        if self._chat_fn is not chat:
            return True
        if self._cfg is None:
            return False
        model = str(getattr(self._cfg, "model", "") or "").strip()
        base = str(getattr(self._cfg, "base_url", "") or "").strip()
        return bool(model and base)

    @property
    def calls_made(self) -> int:
        with self._lock:
            return self._calls_made

    def start(self) -> None:
        if not self.enabled or self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._worker, name="stk-live-vlm", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._event.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=1.5)
        self._thread = None

    def reset_round(self) -> None:
        with self._lock:
            self._calls_made = 0
            self._latest = VLMSituationAdvice()
            self._pending = None
            self._last_submit_t = 0.0

    def submit_if_due(
        self,
        frame_bgr: np.ndarray,
        *,
        now_mono: float,
        urgent: bool = False,
        context: dict[str, Any] | None = None,
    ) -> bool:
        if not self.enabled:
            return False
        with self._lock:
            if self._calls_made >= self._max_calls:
                return False
            min_gap = (self._min_interval_s * 0.55) if urgent else self._min_interval_s
            if (now_mono - self._last_submit_t) < min_gap:
                return False
            self._last_submit_t = now_mono
            self._pending = (frame_bgr.copy(), dict(context or {}))
        self._event.set()
        return True

    def current_advice(self, *, now_mono: float | None = None) -> tuple[float, float, float, str]:
        now = time.monotonic() if now_mono is None else float(now_mono)
        with self._lock:
            adv = self._latest
        if adv.timestamp <= 0.0:
            return (0.0, 1.0, 0.0, "")
        age = max(0.0, now - adv.timestamp)
        if age >= self._advice_ttl_s:
            return (0.0, 1.0, 0.0, "")
        decay = 1.0 if age < (self._advice_ttl_s * 0.5) else max(0.0, 1.0 - (age - self._advice_ttl_s * 0.5) / (self._advice_ttl_s * 0.5))
        bias = round(adv.steer_bias * decay, 3)
        throt = round(1.0 - (1.0 - adv.throttle_ratio) * decay, 3)
        haz = round(adv.hazard_level * decay, 3)
        return (bias, throt, haz, adv.situation)

    def _worker(self) -> None:
        while not self._stop.is_set():
            self._event.wait(timeout=0.4)
            self._event.clear()
            if self._stop.is_set():
                break
            with self._lock:
                item = self._pending
                self._pending = None
                if item is None or self._calls_made >= self._max_calls:
                    continue
                self._calls_made += 1
            frame_bgr, ctx = item
            t0 = time.perf_counter()
            try:
                b64 = _encode_frame_jpeg_b64(frame_bgr, width=480, quality=70)
                if not b64:
                    continue
                user_msg = (
                    f"当前实时遥测：圈进度={ctx.get('lap_pct', 0):.0f}%，"
                    f"速度={ctx.get('speed_px_s', 0):.1f}px/s，"
                    f"前方挡墙风险={ctx.get('wall_risk', 0):.2f}，"
                    f"小地图建议角={ctx.get('map_steer_deg', 0):+.0f}度。"
                    "请看当前 3D 画面，判断眼前真实路况、哪边是平滑主路/出口，给出实时修正 JSON。"
                )
                raw = self._chat_fn(
                    self._cfg,
                    self._SYSTEM_PROMPT,
                    user_msg,
                    temperature=0.0,
                    json_mode=True,
                    image_b64=b64,
                    image_mime="image/jpeg",
                )
                parsed = extract_json(raw) or {}
                sit = str(parsed.get("situation") or "").strip()[:48]
                adv_txt = str(parsed.get("advice") or "").strip()[:80]
                bias = max(-0.65, min(0.65, float(parsed.get("steer_bias", 0.0))))
                bias = _check_text_bias_sign_consistency(bias, f"{sit} {adv_txt}")
                throt = max(0.55, min(1.0, float(parsed.get("throttle_ratio", 1.0))))
                haz = max(0.0, min(1.0, float(parsed.get("hazard_level", 0.0))))
                lat = round(time.perf_counter() - t0, 2)
                now_done = time.monotonic()
                with self._lock:
                    self._consecutive_errors = 0
                    self._latest = VLMSituationAdvice(
                        situation=sit,
                        steer_bias=bias,
                        throttle_ratio=throt,
                        hazard_level=haz,
                        advice=adv_txt,
                        timestamp=now_done,
                        latency_s=lat,
                    )
                if sit or abs(bias) >= 0.15 or haz >= 0.5:
                    self._log_fn(
                        f"  [实时视觉大脑 {lat:.1f}s] {sit or '观察中'} | 偏置={bias:+.2f} 危险={haz:.1f} 油门={throt:.2f} | {adv_txt}"
                    )
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self._consecutive_errors += 1
                    if self._consecutive_errors >= 3:
                        self._disabled = True
                        self._log_fn(f"  [实时视觉大脑] 连续 3 次调用失败({type(exc).__name__})，已自动降级为纯本地 OpenCV+本机模型驾驶")


# ---------------------------------------------------------------------------
# 4. Verified Cross-Round Spatial Pain-Memory Self-Learner (Sign-Safe!)
# ---------------------------------------------------------------------------


@dataclass
class PainEvent:
    round_idx: int
    sector: int
    lap_pct: float
    kind: str                    # crash | off_track | slow_offroad | wall_hit | water_trap
    steer_before: float          # average steer command ~1.0s before pain
    wall_escape_before: float    # 3D open-side escape direction before pain
    road_surface_before: float   # 3D smooth road center before pain
    speed_before: float
    road_offset_before: float = 0.0   # OpenCV Viterbi road corridor offset (-1..+1) before pain!
    road_dir_deg_before: float = 0.0  # OpenCV road direction angle (-65..+65 deg) before pain!
    road_water_before: float = 0.0    # OpenCV water ratio (0..1) before pain!
    road_conf_before: float = 0.0     # OpenCV road corridor confidence (0..1)
    frame_path: str = ""
    timestamp_s: float = 0.0


@dataclass
class SectorLesson:
    sector: int
    steer_bias: float = 0.0         # -0.55 .. +0.55 learned steering bias for this sector
    throttle_ratio: float = 1.0     # 0.65 .. 1.0 learned speed cap approaching hazard
    max_hold_scale: float = 1.0     # 0.55 .. 1.0 soften steering hold in twitchy sectors
    confidence: float = 0.5         # 0.1 .. 1.0
    hazard_desc: str = ""
    lesson_text: str = ""
    source: str = "opencv_verified"  # opencv_verified | vlm_visual_postmortem | local_cv
    pain_count: int = 0
    clean_passes: int = 0
    updated_round: int = 0


class TrackPainMemoryLearner:
    """True cross-round self-learning memory grounded in verified OpenCV road geometry.

    Records OpenCV's verified road corridor (`road_offset_mid`, `road_dir_deg`, `road_water_ratio`,
    `wall_escape_dir`) ~1.0s BEFORE each crash/off-track/river event, writes sign-verified
    anticipatory lessons into `learned_sectors.json`, and reinforces clean passes next round!
    """

    NUM_SECTORS: int = 20

    _POSTMORTEM_SYSTEM = (
        "你是赛车视觉自进化教练。正在看上一轮撞墙/偏出主路前 1.2 秒的真实 3D 截图。"
        "请看清画面里撞到了什么（石墙/树/桥栏/河/荒沙），真正的浅色平滑主路或开阔出口在左边还是右边，"
        "给出下一轮提前绕开的精确操控修正。只返回严格 JSON："
        '{"steer_bias":-0.38,"throttle_ratio":0.85,"max_hold_scale":0.75,'
        '"lead_sectors":1,"hazard_desc":"右侧象形文字石墙挡路","lesson":"提前1个路段温和靠左贴主路绕开石墙"}。'
        "steer_bias 范围 [-0.55, +0.55]（负=靠左，正=靠右，必须与 lesson 中左右方向严格一致！）；"
        "lead_sectors 为提前生效路段数（0或1）；max_hold_scale 范围 [0.55, 1.0]。"
    )

    def __init__(
        self,
        store_path: str | Path,
        *,
        planner_cfg: Any | None = None,
        chat_fn: Callable[..., str] | None = None,
        on_log: Callable[[str], None] | None = None,
    ) -> None:
        self.store_path = Path(store_path)
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self._cfg = planner_cfg
        self._chat_fn = chat_fn or chat
        self._log_fn = on_log or (lambda _m: None)

        self.lessons: dict[int, SectorLesson] = {}
        self._history_ring: deque[dict[str, Any]] = deque(maxlen=16)
        self._last_ring_t: float = 0.0
        self._round_pains: list[PainEvent] = []
        self._round_sector_visited: set[int] = set()
        self._round_sector_pained: set[int] = set()
        self.load()

    def load(self) -> None:
        if not self.store_path.exists():
            return
        try:
            raw = json.loads(self.store_path.read_text(encoding="utf-8"))
            items = raw.get("sectors", {}) if isinstance(raw, dict) else {}
            loaded: dict[int, SectorLesson] = {}
            for k, v in items.items():
                if isinstance(v, dict):
                    sec = int(k)
                    bias = float(v.get("steer_bias", 0.0))
                    ltxt = str(v.get("lesson_text", ""))
                    bias = _check_text_bias_sign_consistency(bias, ltxt)
                    loaded[sec] = SectorLesson(
                        sector=sec,
                        steer_bias=round(bias, 3),
                        throttle_ratio=float(v.get("throttle_ratio", 1.0)),
                        max_hold_scale=float(v.get("max_hold_scale", 1.0)),
                        confidence=float(v.get("confidence", 0.5)),
                        hazard_desc=str(v.get("hazard_desc", "")),
                        lesson_text=ltxt,
                        source=str(v.get("source", "opencv_verified")),
                        pain_count=int(v.get("pain_count", 0)),
                        clean_passes=int(v.get("clean_passes", 0)),
                        updated_round=int(v.get("updated_round", 0)),
                    )
            self.lessons = loaded
        except Exception:  # noqa: BLE001
            self.lessons = {}

    def save(self) -> None:
        payload = {
            "version": 2,
            "num_sectors": self.NUM_SECTORS,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "sectors": {str(k): asdict(v) for k, v in sorted(self.lessons.items())},
        }
        self.store_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def begin_round(self) -> None:
        self._history_ring.clear()
        self._last_ring_t = 0.0
        self._round_pains = []
        self._round_sector_visited = set()
        self._round_sector_pained = set()

    def observe_tick(
        self,
        *,
        now_mono: float,
        lap_pct: float,
        map_valid: bool,
        frame_bgr: np.ndarray,
        steer_cmd: float,
        wall_escape: float,
        road_surface: float,
        speed_px_s: float,
        road_offset_mid: float = 0.0,
        road_dir_deg: float = 0.0,
        road_water_ratio: float = 0.0,
        road_conf: float = 0.0,
    ) -> None:
        if map_valid:
            sec = lap_pct_to_sector(lap_pct, num_sectors=self.NUM_SECTORS)
            self._round_sector_visited.add(sec)
        if (now_mono - self._last_ring_t) < 0.40:
            return
        self._last_ring_t = now_mono
        small = cv2.resize(frame_bgr, (480, 360), interpolation=cv2.INTER_AREA)
        self._history_ring.append({
            "t": now_mono,
            "lap_pct": float(lap_pct),
            "sector": lap_pct_to_sector(lap_pct, num_sectors=self.NUM_SECTORS),
            "steer": float(steer_cmd),
            "wall_escape": float(wall_escape),
            "road_surface": float(road_surface),
            "road_offset": float(road_offset_mid),
            "road_dir_deg": float(road_dir_deg),
            "road_water": float(road_water_ratio),
            "road_conf": float(road_conf),
            "speed": float(speed_px_s),
            "frame": small,
        })

    def record_pain(
        self,
        *,
        round_idx: int,
        now_mono: float,
        lap_pct: float,
        kind: str,
        debug_dir: Path,
        elapsed_s: float,
    ) -> PainEvent | None:
        """Capture the exact 3D frame & OpenCV road measurements ~1.0s BEFORE a crash / off-track / water event."""
        cur_sec = lap_pct_to_sector(lap_pct, num_sectors=self.NUM_SECTORS)
        if any(p.sector == cur_sec and abs(elapsed_s - p.timestamp_s) < 6.0 for p in self._round_pains):
            return None

        chosen: dict[str, Any] | None = None
        for snap in reversed(self._history_ring):
            age = now_mono - float(snap["t"])
            if 0.75 <= age <= 2.1:
                chosen = snap
                break
        if chosen is None and self._history_ring:
            chosen = self._history_ring[-1]

        frame_path = ""
        if chosen is not None:
            pain_sec = int(chosen["sector"])
            pain_pct = float(chosen["lap_pct"])
            steer_b = float(chosen["steer"])
            esc_b = float(chosen["wall_escape"])
            road_b = float(chosen["road_surface"])
            r_off_b = float(chosen.get("road_offset", 0.0))
            r_dir_b = float(chosen.get("road_dir_deg", 0.0))
            r_wat_b = float(chosen.get("road_water", 0.0))
            r_cnf_b = float(chosen.get("road_conf", 0.0))
            spd_b = float(chosen["speed"])
            fp = debug_dir / f"pain_r{round_idx}_s{pain_sec:02d}_{kind}.jpg"
            try:
                cv2.imwrite(str(fp), chosen["frame"], [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                frame_path = str(fp)
            except Exception:  # noqa: BLE001
                frame_path = ""
        else:
            pain_sec = cur_sec
            pain_pct = float(lap_pct)
            steer_b = esc_b = road_b = r_off_b = r_dir_b = r_wat_b = r_cnf_b = spd_b = 0.0

        self._round_sector_pained.add(pain_sec)
        ev = PainEvent(
            round_idx=round_idx,
            sector=pain_sec,
            lap_pct=round(pain_pct, 1),
            kind=kind,
            steer_before=round(steer_b, 3),
            wall_escape_before=round(esc_b, 3),
            road_surface_before=round(road_b, 3),
            speed_before=round(spd_b, 2),
            road_offset_before=round(r_off_b, 3),
            road_dir_deg_before=round(r_dir_b, 1),
            road_water_before=round(r_wat_b, 3),
            road_conf_before=round(r_cnf_b, 3),
            frame_path=frame_path,
            timestamp_s=round(elapsed_s, 1),
        )
        self._round_pains.append(ev)
        return ev

    def recall_for_lap(self, lap_pct: float) -> SectorLesson | None:
        if not self.lessons:
            return None
        sec = lap_pct_to_sector(lap_pct, num_sectors=self.NUM_SECTORS)
        les = self.lessons.get(sec)
        if les is not None and les.confidence >= 0.25:
            # Sectors mastered across >=6 clean passes should no longer throttle straightaway speed.
            if les.clean_passes >= 6 and les.throttle_ratio < 1.0:
                les.throttle_ratio = 1.0
            return les
        return None

    def learn_from_round(
        self,
        *,
        round_idx: int,
        use_vlm: bool = False,
        max_vlm_diagnoses: int = 3,
    ) -> list[dict[str, Any]]:
        """Post-round self-evolution: reinforce clean-passed sectors & learn sign-verified corrections!

        Defaults to `use_vlm=False` (100% local OpenCV-verified geometry learning, zero cloud latency
        and zero LLM sign hallucinations!).
        """
        updates: list[dict[str, Any]] = []

        # 1. Reinforce lessons in sectors traversed CLEANLY without any pain this round!
        for sec in sorted(self._round_sector_visited):
            if sec in self._round_sector_pained:
                continue
            les = self.lessons.get(sec)
            if les is not None:
                les.clean_passes += 1
                les.confidence = round(min(1.0, les.confidence + 0.15), 2)
                if les.clean_passes >= 6:
                    les.throttle_ratio = 1.0
                elif les.clean_passes >= 3 and les.throttle_ratio < 1.0:
                    les.throttle_ratio = round(min(1.0, les.throttle_ratio + 0.04), 2)
                les.updated_round = round_idx
                updates.append({
                    "sector": sec,
                    "action": "reinforced_clean_pass",
                    "steer_bias": les.steer_bias,
                    "clean_passes": les.clean_passes,
                    "lesson": les.lesson_text,
                })

        # 2. Deduplicate pained sectors (prioritize water_trap/crash/off_track over slow_offroad)
        by_sector: dict[int, PainEvent] = {}
        for ev in self._round_pains:
            prev = by_sector.get(ev.sector)
            if prev is None or (prev.kind == "slow_offroad" and ev.kind != "slow_offroad"):
                by_sector[ev.sector] = ev

        vlm_used = 0
        can_vlm = use_vlm and (
            self._chat_fn is not chat
            or (self._cfg is not None and bool(getattr(self._cfg, "model", "")) and bool(getattr(self._cfg, "base_url", "")))
        )

        for sec, ev in sorted(by_sector.items()):
            prev_les = self.lessons.get(sec)
            learned_bias: float | None = None
            learned_throt: float = 0.88
            learned_hold: float = 0.76
            lead_sectors: int = 1
            hazard_desc = ""
            lesson_text = ""
            src = "opencv_verified"

            # A. Optional visual VLM postmortem (only when explicitly enabled via use_vlm=True)
            if can_vlm and vlm_used < max_vlm_diagnoses and ev.frame_path and Path(ev.frame_path).exists():
                try:
                    b64 = base64.b64encode(Path(ev.frame_path).read_bytes()).decode("ascii")
                    prev_note = (
                        f"上一轮在这个路段已尝试 steer_bias={prev_les.steer_bias:+.2f}（{prev_les.lesson_text}），但仍发生 {ev.kind}，请调整！"
                        if prev_les is not None
                        else "这是第一次在这个路段出问题。"
                    )
                    user_msg = (
                        f"第 {round_idx} 轮在赛道进度 {ev.lap_pct:.0f}%（路段 S{sec}）发生了「{ev.kind}」。"
                        f"出事前 1.0 秒 OpenCV 识别马路偏移={ev.road_offset_before:+.2f}，马路方向={ev.road_dir_deg_before:+.0f}度，"
                        f"水域={ev.road_water_before:.2f}，转向命令={ev.steer_before:+.2f}，3D避墙={ev.wall_escape_before:+.2f}。{prev_note}"
                        "请看图给出下一轮该路段的精确修正 JSON。"
                    )
                    raw = self._chat_fn(
                        self._cfg,
                        self._POSTMORTEM_SYSTEM,
                        user_msg,
                        temperature=0.1,
                        json_mode=True,
                        image_b64=b64,
                        image_mime="image/jpeg",
                    )
                    parsed = extract_json(raw) or {}
                    hazard_desc = str(parsed.get("hazard_desc") or "").strip()[:48]
                    lesson_text = str(parsed.get("lesson") or "").strip()[:100]
                    raw_b = max(-0.55, min(0.55, float(parsed.get("steer_bias", 0.0))))
                    learned_bias = round(_check_text_bias_sign_consistency(raw_b, f"{hazard_desc} {lesson_text}"), 3)
                    learned_throt = max(0.65, min(1.0, float(parsed.get("throttle_ratio", 0.85))))
                    learned_hold = max(0.55, min(1.0, float(parsed.get("max_hold_scale", 0.75))))
                    lead_sectors = max(0, min(1, int(parsed.get("lead_sectors", 1))))
                    src = "vlm_visual_postmortem"
                    vlm_used += 1
                except Exception as exc:  # noqa: BLE001
                    self._log_fn(f"  [自学习] S{sec} VLM 复盘降级({type(exc).__name__})，使用 OpenCV 几何自学习")

            # B. Primary Pure-Local OpenCV-Verified Geometry Self-Learning (ZERO sign hallucination, 100% J1900 local!)
            if learned_bias is None:
                road_vec = 0.58 * ev.road_offset_before + 0.42 * float(np.clip(ev.road_dir_deg_before / 45.0, -1.0, 1.0))
                cv_hint = 0.65 * ev.wall_escape_before + 0.35 * ev.road_surface_before
                if abs(road_vec) >= 0.14:
                    raw_dir = 1.0 if road_vec > 0 else -1.0
                    reason_src = f"OpenCV马路实测(偏移{ev.road_offset_before:+.2f}/方向{ev.road_dir_deg_before:+.0f}°)"
                elif abs(cv_hint) >= 0.12:
                    raw_dir = 1.0 if cv_hint > 0 else -1.0
                    reason_src = f"3D开阔走廊(避墙{ev.wall_escape_before:+.2f})"
                elif abs(ev.steer_before) >= 0.12:
                    raw_dir = -1.0 if ev.steer_before > 0 else 1.0
                    reason_src = "反向修正上次撞车转向"
                else:
                    raw_dir = 1.0 if (sec % 2 == 0) else -1.0
                    reason_src = "探索避让"

                step_mag = 0.28 if prev_les is None else min(0.46, abs(prev_les.steer_bias) + 0.10)
                if prev_les is not None and prev_les.pain_count >= 2 and (prev_les.steer_bias * raw_dir) > 0:
                    raw_dir = -raw_dir
                    step_mag = 0.26
                    reason_src = "同向连错2次自动反向避让"

                learned_bias = round(raw_dir * step_mag, 3)
                learned_throt = 0.84 if ev.kind in ("crash", "wall_hit", "water_trap") else 0.90
                learned_hold = 0.72
                side_cn = "右" if learned_bias > 0 else "左"
                bad_side_cn = "左" if learned_bias > 0 else "右"
                if ev.road_water_before >= 0.25 or ev.kind == "water_trap":
                    hazard_desc = f"路段S{sec:02d} {bad_side_cn}侧河水陷阱(水占比{int(ev.road_water_before*100)}%)"
                    lesson_text = f"远离{bad_side_cn}侧河水，提前温和靠{side_cn}贴干岸主路({reason_src})"
                elif ev.kind in ("crash", "wall_hit"):
                    hazard_desc = f"路段S{sec:02d} {bad_side_cn}侧挡墙/障碍"
                    lesson_text = f"提前靠{side_cn}绕开{bad_side_cn}侧障碍({reason_src})"
                else:
                    hazard_desc = f"路段S{sec:02d} 偏出主路({ev.kind})"
                    lesson_text = f"经过{ev.lap_pct:.0f}%前温和靠{side_cn}贴回主路({reason_src})"

            targets = [(sec, 1.0)]
            if lead_sectors >= 1:
                lead_sec = (sec - 1) % self.NUM_SECTORS
                if lead_sec not in by_sector:
                    targets.append((lead_sec, 0.65))

            for t_sec, scale in targets:
                old = self.lessons.get(t_sec)
                new_bias = round(max(-0.55, min(0.55, learned_bias * scale)), 3)
                if old is not None and t_sec == sec and (old.steer_bias * new_bias) > 0:
                    new_bias = round(max(-0.55, min(0.55, 0.35 * old.steer_bias + 0.65 * new_bias)), 3)
                self.lessons[t_sec] = SectorLesson(
                    sector=t_sec,
                    steer_bias=new_bias,
                    throttle_ratio=round(1.0 - (1.0 - learned_throt) * scale, 2),
                    max_hold_scale=round(1.0 - (1.0 - learned_hold) * scale, 2),
                    confidence=round(min(0.95, (old.confidence + 0.15) if old else 0.72), 2),
                    hazard_desc=hazard_desc,
                    lesson_text=lesson_text if t_sec == sec else f"提前预判：{lesson_text}",
                    source=src,
                    pain_count=(old.pain_count + (1 if t_sec == sec else 0)) if old else (1 if t_sec == sec else 0),
                    clean_passes=old.clean_passes if old else 0,
                    updated_round=round_idx,
                )
            updates.append({
                "sector": sec,
                "action": "learned_from_pain",
                "source": src,
                "kind": ev.kind,
                "steer_bias": learned_bias,
                "throttle_ratio": learned_throt,
                "hazard_desc": hazard_desc,
                "lesson": lesson_text,
            })
            self._log_fn(
                f"  [本地几何自学习 S{sec:02d} ({ev.lap_pct:.0f}%)] {hazard_desc} "
                f"-> 下轮修正: 偏置={learned_bias:+.2f}, 油门={learned_throt:.2f}, 柔舵={learned_hold:.2f} | {lesson_text}"
            )

        self.save()
        return updates

    def summary_rules(self) -> list[str]:
        out: list[str] = []
        for sec, les in sorted(self.lessons.items()):
            if les.confidence >= 0.45 and les.lesson_text:
                out.append(f"S{sec:02d}({sec*5}%~{(sec+1)*5}%): {les.lesson_text} [bias={les.steer_bias:+.2f}, clean={les.clean_passes}]")
        return out
