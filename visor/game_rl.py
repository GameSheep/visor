"""Pure-NumPy + OpenCV Visual State Encoder and Return-Conditioned RL / Sequence Policy.

Inspired by Royale-RL (CV state representation + Decision Transformer Return-to-Go conditioning +
offline/online Replay Buffer updates) while running with ZERO heavy DL dependencies (>5,000 Hz
inference on CPU):
1. `VisualStateEncoder` (32-dim normalized `float32` vector in <2ms/frame):
   - Screen-state one-hot, brightness/contrast, HP/MP HUD ratios, left/right motion energy,
     3x3 spatial HSV zone embeddings, and danger flags.
   - Powers BOTH visual-similarity memory recall (Open Game Agent) AND fast RL policy inference.
2. `ReturnConditionedLinearPolicy`:
   - Conditions discrete macro-action logits on `[state_vec, target_return_to_go, bias]`
     (Decision-Transformer paradigm) AND supports TD(0) Bellman Q-learning updates directly from
     `ExperienceReplayBuffer`.
   - Supports `.npz` + JSON persistence for genuine cross-session skill improvement.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from .game_tools import analyze_game_hud

FEATURE_DIM = 32
_SCREEN_STATES = ("active_screen", "loading_or_black", "white_transition", "cutscene_letterbox")


def cosine_similarity(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> float:
    """Cosine similarity in [-1.0, 1.0] between two visual state vectors."""
    va = np.asarray(a, dtype=np.float32).ravel()
    vb = np.asarray(b, dtype=np.float32).ravel()
    if va.size == 0 or vb.size == 0 or va.size != vb.size:
        return 0.0
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


class VisualStateEncoder:
    """Fast (<2ms) OpenCV+NumPy visual state encoder producing a fixed 32-dim float32 embedding."""

    dim: int = FEATURE_DIM

    def __init__(self) -> None:
        self._prev_gray_small: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_gray_small = None

    def encode(self, frame: np.ndarray | None, *, hud: dict[str, Any] | None = None) -> np.ndarray:
        """Encode a BGR game frame into a normalized 32-dim state vector."""
        vec = np.zeros(FEATURE_DIM, dtype=np.float32)
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return vec

        info = hud if hud is not None else analyze_game_hud(frame)
        st = str(info.get("state") or "active_screen")
        if st in _SCREEN_STATES:
            vec[_SCREEN_STATES.index(st)] = 1.0

        brightness = float(info.get("brightness", 0.0) or 0.0) / 255.0
        contrast = min(1.0, float(info.get("contrast", 0.0) or 0.0) / 100.0)
        hp = info.get("hp_ratio_est")
        mp = info.get("mp_ratio_est")
        hp_val = float(hp) if isinstance(hp, (int, float)) else 0.5
        mp_val = float(mp) if isinstance(mp, (int, float)) else 0.5
        vec[4] = brightness
        vec[5] = contrast
        vec[6] = max(0.0, min(1.0, hp_val))
        vec[7] = max(0.0, min(1.0, mp_val))

        # Downsample once to 96x54 for ultra-fast motion & 3x3 spatial HSV grid (<0.5ms)
        small = cv2.resize(frame, (96, 54), interpolation=cv2.INTER_AREA)
        gray_s = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
        if self._prev_gray_small is not None and self._prev_gray_small.shape == gray_s.shape:
            diff = cv2.absdiff(gray_s, self._prev_gray_small).astype(np.float32) / 255.0
            vec[8] = float(np.mean(diff))
            vec[9] = float(np.mean(diff[:, :48]))   # left-arena motion
            vec[10] = float(np.mean(diff[:, 48:]))  # right-arena motion
        self._prev_gray_small = gray_s

        # 3x3 spatial grid HSV (Hue + Saturation per cell -> 18 dims [11..28])
        if small.ndim == 3:
            hsv_s = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)
            idx = 11
            for r in range(3):
                y0, y1 = r * 18, (r + 1) * 18
                for c in range(3):
                    x0, x1 = c * 32, (c + 1) * 32
                    cell = hsv_s[y0:y1, x0:x1]
                    vec[idx] = float(np.mean(cell[:, :, 0])) / 180.0
                    vec[idx + 1] = float(np.mean(cell[:, :, 1])) / 255.0
                    idx += 2

        # Danger/tactical flags [29..31]
        vec[29] = 1.0 if (isinstance(hp, (int, float)) and hp < 0.30) else 0.0
        vec[30] = 1.0 if (isinstance(mp, (int, float)) and mp < 0.25) else 0.0
        vec[31] = 1.0 if vec[8] > 0.12 else 0.0
        return vec


def state_dict_to_vector(state: dict[str, Any], dim: int = FEATURE_DIM) -> np.ndarray:
    """Convert either an already-encoded `state['visual_vec']` or scalar HUD state dict into a float32 vector."""
    raw_v = state.get("visual_vec")
    if isinstance(raw_v, (list, tuple, np.ndarray)) and len(raw_v) == dim:
        return np.asarray(raw_v, dtype=np.float32)
    vec = np.zeros(dim, dtype=np.float32)
    st = str(state.get("screen_state") or state.get("state") or "active_screen")
    if st in _SCREEN_STATES:
        vec[_SCREEN_STATES.index(st)] = 1.0
    vec[4] = float(state.get("brightness", 0.0) or 0.0) / 255.0
    hp = state.get("hp_ratio", state.get("hp_ratio_est"))
    mp = state.get("mp_ratio", state.get("mp_ratio_est"))
    vec[6] = float(hp) if isinstance(hp, (int, float)) else 0.5
    vec[7] = float(mp) if isinstance(mp, (int, float)) else 0.5
    # Allow custom numeric game features (e.g. elixir, enemy_count, gold) to occupy slots 11..28 deterministically
    extra_keys = sorted(
        k for k, v in state.items()
        if k not in {"visual_vec", "screen_state", "state", "brightness", "contrast", "hp_ratio", "hp_ratio_est", "mp_ratio", "mp_ratio_est"}
        and isinstance(v, (int, float, bool))
    )
    for offset, k in enumerate(extra_keys[:18]):
        val = float(state[k])
        vec[11 + offset] = math.tanh(val / 10.0) if abs(val) > 1.0 else val
    vec[29] = 1.0 if (isinstance(hp, (int, float)) and hp < 0.30) else 0.0
    vec[30] = 1.0 if (isinstance(mp, (int, float)) and mp < 0.25) else 0.0
    return vec


class ReturnConditionedLinearPolicy:
    """Pure-NumPy Return-to-Go conditioned sequence policy + TD(0) linear Q-learner.

    Input feature vector `x = [state_vec (dim), clipped_rtg (1), 1.0]` -> `W @ x` produces
    action scores/logits for every registered semantic action in <0.1ms!
    """

    def __init__(
        self,
        actions: Sequence[str],
        *,
        state_dim: int = FEATURE_DIM,
        seed: int = 42,
    ) -> None:
        if not actions:
            raise ValueError("ReturnConditionedLinearPolicy requires at least one action name")
        self.actions: list[str] = list(dict.fromkeys(str(a) for a in actions))
        self.action_to_idx: dict[str, int] = {a: i for i, a in enumerate(self.actions)}
        self.state_dim = int(state_dim)
        self.in_dim = self.state_dim + 2  # [state_vec, target_rtg, bias]
        rng = np.random.default_rng(seed)
        self.W = (rng.normal(0.0, 0.02, size=(len(self.actions), self.in_dim))).astype(np.float32)
        self._rng = rng
        self.updates: int = 0

    def _featurize(self, state: dict[str, Any] | np.ndarray, target_rtg: float) -> np.ndarray:
        s = np.asarray(state, dtype=np.float32).ravel() if isinstance(state, np.ndarray) else state_dict_to_vector(state, self.state_dim)
        if s.size != self.state_dim:
            padded = np.zeros(self.state_dim, dtype=np.float32)
            n = min(s.size, self.state_dim)
            padded[:n] = s[:n]
            s = padded
        rtg_scaled = float(math.tanh(float(target_rtg) / 5.0))
        out = np.empty(self.in_dim, dtype=np.float32)
        out[: self.state_dim] = s
        out[self.state_dim] = rtg_scaled
        out[self.state_dim + 1] = 1.0
        return out

    def score_actions(self, state: dict[str, Any] | np.ndarray, *, target_rtg: float = 1.0) -> dict[str, float]:
        x = self._featurize(state, target_rtg)
        logits = self.W @ x
        return {a: float(logits[i]) for i, a in enumerate(self.actions)}

    def select_action(
        self,
        state: dict[str, Any] | np.ndarray,
        *,
        target_rtg: float = 1.0,
        allowed_actions: Sequence[str] | None = None,
        epsilon: float = 0.0,
    ) -> tuple[str, dict[str, Any]]:
        """Select a semantic macro-action conditioned on desired Return-to-Go (`<0.1ms`)."""
        candidates = (
            [a for a in allowed_actions if a in self.action_to_idx]
            if allowed_actions is not None
            else list(self.actions)
        )
        if not candidates:
            candidates = list(self.actions)
        if epsilon > 0.0 and float(self._rng.random()) < epsilon:
            choice = candidates[int(self._rng.integers(0, len(candidates)))]
            return choice, {}
        x = self._featurize(state, target_rtg)
        logits = self.W @ x
        best_act = max(candidates, key=lambda a: float(logits[self.action_to_idx[a]]))
        return best_act, {}

    def train_offline_dt(
        self,
        buffer: Any,
        *,
        epochs: int = 25,
        lr: float = 0.15,
        l2: float = 1e-4,
        reward_weight: bool = True,
    ) -> dict[str, float]:
        """Offline Decision-Transformer style return-conditioned cross-entropy training from ReplayBuffer."""
        transitions = buffer.sample(len(buffer), prioritized=False) if len(buffer) > 0 else []
        samples: list[tuple[np.ndarray, int, float]] = []
        for tr in transitions:
            idx = self.action_to_idx.get(str(tr.action))
            if idx is None:
                continue
            rtg = float(tr.return_to_go if tr.return_to_go != 0.0 else tr.reward)
            x = self._featurize(tr.state, rtg)
            # Upweight positive-return transitions so policy imitates winning decisions
            w = max(0.15, 1.0 + float(math.tanh(rtg))) if reward_weight else 1.0
            samples.append((x, idx, w))
        if not samples:
            return {"samples": 0, "initial_loss": 0.0, "final_loss": 0.0, "accuracy": 0.0, "updates": float(self.updates)}

        X = np.stack([s[0] for s in samples], axis=0)  # (N, D)
        y = np.array([s[1] for s in samples], dtype=np.int64)  # (N,)
        sw = np.array([s[2] for s in samples], dtype=np.float32)
        sw = sw / max(1e-6, float(np.mean(sw)))
        n = len(samples)

        def _loss_and_acc() -> tuple[float, float]:
            logits = X @ self.W.T  # (N, A)
            logits = logits - np.max(logits, axis=1, keepdims=True)
            exp_l = np.exp(logits)
            probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
            ce = -np.log(np.clip(probs[np.arange(n), y], 1e-7, 1.0))
            loss = float(np.mean(ce * sw))
            acc = float(np.mean(np.argmax(logits, axis=1) == y))
            return loss, acc

        init_loss, _ = _loss_and_acc()
        for _ in range(max(1, int(epochs))):
            logits = X @ self.W.T
            logits = logits - np.max(logits, axis=1, keepdims=True)
            exp_l = np.exp(logits)
            probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
            probs[np.arange(n), y] -= 1.0
            probs *= sw[:, None] / float(n)
            grad = probs.T @ X + l2 * self.W  # (A, D)
            self.W -= float(lr) * grad.astype(np.float32)
            self.updates += 1
        final_loss, final_acc = _loss_and_acc()
        return {
            "samples": float(n),
            "initial_loss": round(init_loss, 4),
            "final_loss": round(final_loss, 4),
            "accuracy": round(final_acc, 4),
            "updates": float(self.updates),
        }

    def train_td_q(
        self,
        buffer: Any,
        *,
        epochs: int = 15,
        lr: float = 0.08,
        gamma: float = 0.95,
        l2: float = 1e-4,
    ) -> dict[str, float]:
        """Online/offline TD(0) Bellman Q-learning update directly from ReplayBuffer transitions."""
        transitions = buffer.sample(len(buffer), prioritized=False) if len(buffer) > 0 else []
        valid = [tr for tr in transitions if str(tr.action) in self.action_to_idx]
        if not valid:
            return {"samples": 0, "initial_td_err": 0.0, "final_td_err": 0.0, "updates": float(self.updates)}

        init_err = 0.0
        final_err = 0.0
        for ep in range(max(1, int(epochs))):
            sq_errs: list[float] = []
            for tr in valid:
                a_idx = self.action_to_idx[str(tr.action)]
                x = self._featurize(tr.state, 1.0)
                q_pred = float(np.dot(self.W[a_idx], x))
                if tr.done:
                    target = float(tr.reward)
                else:
                    x_next = self._featurize(tr.next_state, 1.0)
                    target = float(tr.reward) + float(gamma) * float(np.max(self.W @ x_next))
                td_err = target - q_pred
                sq_errs.append(td_err * td_err)
                self.W[a_idx] += float(lr) * (td_err * x - l2 * self.W[a_idx]).astype(np.float32)
                self.updates += 1
            mse = float(np.mean(sq_errs))
            if ep == 0:
                init_err = mse
            final_err = mse
        return {
            "samples": float(len(valid)),
            "initial_td_err": round(init_err, 5),
            "final_td_err": round(final_err, 5),
            "updates": float(self.updates),
        }

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            out,
            W=self.W,
            meta=np.array([json.dumps({"actions": self.actions, "state_dim": self.state_dim, "updates": self.updates})]),
        )
        return out if out.suffix == ".npz" else out.with_suffix(".npz")

    @classmethod
    def load(cls, path: str | Path) -> "ReturnConditionedLinearPolicy":
        p = Path(path)
        if not p.exists() and p.with_suffix(".npz").exists():
            p = p.with_suffix(".npz")
        data = np.load(p, allow_pickle=False)
        meta = json.loads(str(data["meta"][0]))
        pol = cls(meta["actions"], state_dim=int(meta["state_dim"]))
        pol.W = data["W"].astype(np.float32)
        pol.updates = int(meta.get("updates", 0))
        return pol
