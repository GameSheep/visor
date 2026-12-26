"""Self-supervised CPU 9-sector traversability learner for WoW Classic.

Closes the vision perception self-learning gap with zero GPU/PyTorch dependency
(<0.1 ms inference on J1900 CPU):
  1. Reuses the 16 biome-independent physical features extracted per sector by
     `scan_forward_corridor(..., include_features=True)`.
  2. Automatically mines ground-truth training labels from TWO sources:
     - Physical GPS displacement in `logs/wow-bot.jsonl` (+ `.1`) paired with saved
       `raw_img` / `debug_img` screenshots (`w_held=True & moved >= 1.8 yd` -> clear 0.0;
       `w_held=True & moved <= 0.15 yd` in obstacle stall -> blocked 1.0).
     - Human review verdicts in `logs/wow-review-feedback*.json`
       (`这里应判阻挡` -> 1.0, `这里不应避障` -> 0.0, human-approved OpenCV verdicts).
  3. Trains an L2-regularized logistic regression (`SectorTraversabilityModel`) with
     stratified K-fold cross-validation + strict control regression gating, and saves
     weights atomically in `.npz` (`allow_pickle=False`).
  4. Integrates into `scan_forward_corridor(..., learned_model=model)` as a bounded
     residual refinement (`+-0.18`), so deterministic physical cues remain rock-solid
     while real-world edge cases self-improve over time.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from .tirisfal_route import dist_yards
from .visual_obstacle import scan_forward_corridor

FEATURE_DIM = 16


@dataclass(frozen=True)
class LabeledSectorSample:
    features: tuple[float, ...]  # 16-dim feature vector (center sector)
    label: float  # 0.0 = walkable / clear, 1.0 = blocked
    source: str  # "physical_gps" | "review_tag" | "review_approve"
    image_rel: str = ""
    weight: float = 1.0


def extract_sector_features(frame: np.ndarray | None) -> np.ndarray | None:
    """Extract `(9, 16)` float32 physical sector features from a BGR frame (<4 ms)."""
    scan = scan_forward_corridor(frame, include_features=True)
    if not scan.valid or scan.sector_features is None:
        return None
    arr = np.asarray(scan.sector_features, dtype=np.float32)
    if arr.shape != (9, FEATURE_DIM):
        return None
    return arr


def _read_bgr(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    buf = np.fromfile(str(path), dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def collect_training_samples(
    repo_root: Path | str,
    *,
    max_samples: int = 400,
) -> list[LabeledSectorSample]:
    """Mine center-sector traversability labels from human review feedback + physical GPS logs."""
    root = Path(repo_root)
    samples: list[LabeledSectorSample] = []
    seen_imgs: set[str] = set()

    # Source 1: Human review feedback (highest-signal explicit obstacle tags + approved verdicts)
    for fb_path in sorted((root / "logs").glob("wow-review-feedback*.json")):
        try:
            data = json.loads(fb_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        items = data.get("items") or {}
        if not isinstance(items, dict):
            continue
        for item in items.values():
            if len(samples) >= max_samples:
                break
            if not isinstance(item, dict):
                continue
            rel = str(item.get("image_rel") or "").strip()
            if not rel or rel in seen_imgs:
                continue
            tags = set(item.get("tags") or [])
            status = str(item.get("status") or "")
            label: float | None = None
            src = ""
            wt = 1.0
            if "这里应判阻挡" in tags:
                label, src, wt = 1.0, "review_tag", 2.0
            elif "这里不应避障" in tags:
                label, src, wt = 0.0, "review_tag", 2.0
            elif status == "approve" and item.get("new_center_risk") is not None:
                try:
                    cr = float(item["new_center_risk"])
                except (TypeError, ValueError):
                    cr = -1.0
                if cr >= 0.65:
                    label, src, wt = 1.0, "review_approve", 1.0
                elif 0.0 <= cr <= 0.45:
                    label, src, wt = 0.0, "review_approve", 1.0
            if label is None:
                continue
            img_path = Path(rel) if Path(rel).is_absolute() else (root / rel)
            frame = _read_bgr(img_path)
            if frame is None:
                continue
            feats = extract_sector_features(frame)
            if feats is None:
                continue
            seen_imgs.add(rel)
            samples.append(
                LabeledSectorSample(
                    features=tuple(float(v) for v in feats[4]),
                    label=label,
                    source=src,
                    image_rel=rel,
                    weight=wt,
                )
            )

    # Source 2: Self-supervised physical GPS displacement from live logs paired with saved frames
    log_files = [root / "logs" / "wow-bot.jsonl", root / "logs" / "wow-bot.jsonl.1"]
    def _extract_xy(sn: dict[str, Any]) -> tuple[float, float] | None:
        pos = sn.get("pos")
        if isinstance(pos, (list, tuple)) and len(pos) == 2:
            try:
                return float(pos[0]), float(pos[1])
            except (TypeError, ValueError):
                return None
        if sn.get("x") is not None and sn.get("y") is not None:
            try:
                return float(sn["x"]), float(sn["y"])
            except (TypeError, ValueError):
                return None
        return None

    # Hold the most recent straight-walking raw_img anchor and settle it ~5-12 steps later
    # ONLY if W stayed held with zero turn commands (so turning away from a wall is never mislabeled clear!).
    pending_anchor: tuple[str, int, float, float, int, float | None] | None = None
    _TURN_KEYS = frozenset({"LEFT", "RIGHT", "A", "D", "Q", "E", "S"})
    for lp in log_files:
        if not lp.is_file() or len(samples) >= max_samples:
            break
        step_idx = 0
        pending_anchor = None
        with lp.open("r", encoding="utf-8-sig", errors="ignore") as fh:
            for raw_ln in fh:
                if len(samples) >= max_samples:
                    break
                s = raw_ln.strip()
                if not s:
                    continue
                try:
                    row = json.loads(s)
                except ValueError:
                    continue
                if row.get("event") != "step":
                    continue
                step_idx += 1
                snap = row.get("snap") or {}
                if not isinstance(snap, dict):
                    pending_anchor = None
                    continue
                xy = _extract_xy(snap)
                zh = int(snap.get("zone") or snap.get("zone_hash") or 32560)
                if xy is None or snap.get("combat") or snap.get("dead") or snap.get("ghost"):
                    pending_anchor = None
                    continue
                cmds = row.get("cmds") or []
                turned = any(
                    isinstance(c, dict) and str(c.get("key") or "").upper() in _TURN_KEYS
                    for c in cmds
                )
                nav = row.get("nav") or {}
                cur_hdg = nav.get("measured_deg") if isinstance(nav, dict) else None
                if pending_anchor is not None:
                    a_rel, a_zh, ax, ay, a_idx, a_hdg = pending_anchor
                    delta_steps = step_idx - a_idx
                    hdg_drifted = (
                        a_hdg is not None
                        and cur_hdg is not None
                        and abs(((float(cur_hdg) - float(a_hdg) + 180.0) % 360.0) - 180.0) > 15.0
                    )
                    st_name = str(row.get("state") or "")
                    if a_zh != zh or delta_steps > 16:
                        pending_anchor = None
                    elif st_name in ("WALL_LEARN", "SLOPE_CLIMB", "WALL_HOP", "STUCK_ESCAPE", "QUEST_REROUTE") and delta_steps >= 2:
                        moved = dist_yards(ax, ay, xy[0], xy[1], zone_hash=zh)
                        if 0.0 <= moved <= 0.35 and a_rel not in seen_imgs:
                            img_path = Path(a_rel) if Path(a_rel).is_absolute() else (root / a_rel)
                            frame = _read_bgr(img_path)
                            if frame is not None:
                                feats = extract_sector_features(frame)
                                if feats is not None:
                                    seen_imgs.add(a_rel)
                                    samples.append(
                                        LabeledSectorSample(
                                            features=tuple(float(v) for v in feats[4]),
                                            label=1.0,
                                            source="physical_gps",
                                            image_rel=a_rel,
                                            weight=1.5,
                                        )
                                    )
                        pending_anchor = None
                    elif turned or hdg_drifted or not row.get("w_held"):
                        pending_anchor = None
                    elif delta_steps >= 6:
                        moved = dist_yards(ax, ay, xy[0], xy[1], zone_hash=zh)
                        lbl: float | None = None
                        if 3.2 <= moved <= 16.0:
                            lbl = 0.0
                        elif 0.0 <= moved <= 0.20:
                            lbl = 1.0
                        if lbl is not None and a_rel not in seen_imgs:
                            img_path = Path(a_rel) if Path(a_rel).is_absolute() else (root / a_rel)
                            frame = _read_bgr(img_path)
                            if frame is not None:
                                feats = extract_sector_features(frame)
                                if feats is not None:
                                    seen_imgs.add(a_rel)
                                    samples.append(
                                        LabeledSectorSample(
                                            features=tuple(float(v) for v in feats[4]),
                                            label=lbl,
                                            source="physical_gps",
                                            image_rel=a_rel,
                                            weight=1.2,
                                        )
                                    )
                        pending_anchor = None
                raw_rel = str(row.get("raw_img") or "").strip()
                if pending_anchor is None and raw_rel and raw_rel not in seen_imgs and row.get("w_held") and not turned:
                    pending_anchor = (
                        raw_rel,
                        zh,
                        xy[0],
                        xy[1],
                        step_idx,
                        float(cur_hdg) if cur_hdg is not None else None,
                    )
    return samples


class SectorTraversabilityModel:
    """Pure-NumPy L2-regularized logistic regression for 9-sector obstacle risk (<0.1 ms)."""

    def __init__(
        self,
        weights: np.ndarray | None = None,
        bias: float = 0.0,
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
        *,
        max_residual: float = 0.18,
        trained_pos: int = 0,
        trained_neg: int = 0,
    ) -> None:
        self.weights = (
            np.asarray(weights, dtype=np.float32).reshape(FEATURE_DIM)
            if weights is not None
            else np.zeros(FEATURE_DIM, dtype=np.float32)
        )
        self.bias = float(bias)
        self.mean = (
            np.asarray(mean, dtype=np.float32).reshape(FEATURE_DIM)
            if mean is not None
            else np.full(FEATURE_DIM, 0.5, dtype=np.float32)
        )
        self.std = (
            np.asarray(std, dtype=np.float32).reshape(FEATURE_DIM)
            if std is not None
            else np.full(FEATURE_DIM, 0.25, dtype=np.float32)
        )
        self.std = np.where(self.std < 1e-5, 1.0, self.std).astype(np.float32)
        self.max_residual = float(max_residual)
        self.trained_pos = max(0, int(trained_pos))
        self.trained_neg = max(0, int(trained_neg))
        self.dirty = False

    @property
    def ready(self) -> bool:
        """Only influence live OpenCV risk once balanced positive & negative evidence exists."""
        if self.trained_pos >= 3 and self.trained_neg >= 3:
            return True
        # Legacy .npz models trained offline without counters still have non-zero fitted weights.
        return self.trained_pos == 0 and self.trained_neg == 0 and float(np.linalg.norm(self.weights)) > 1e-4

    def online_update(
        self,
        features: Iterable[float],
        label: float,
        *,
        lr: float = 0.08,
        l2: float = 0.12,
        weight: float = 1.0,
    ) -> float | None:
        """Bounded online L2-SGD update from one verified physical clear/blocked observation."""
        x = np.asarray(list(features), dtype=np.float32).reshape(-1)
        if x.shape != (FEATURE_DIM,) or not bool(np.all(np.isfinite(x))):
            return None
        y = 1.0 if float(label) >= 0.5 else 0.0
        xn = np.clip((x - self.mean) / self.std, -4.0, 4.0)
        logit = float(np.clip(float(xn @ self.weights) + self.bias, -20.0, 20.0))
        prob = 1.0 / (1.0 + float(np.exp(-logit)))
        eff_w = max(0.25, min(3.0, float(weight)))
        if y < 0.5 and self.trained_neg > self.trained_pos * 1.5:
            eff_w *= max(0.15, (self.trained_pos + 10.0) / (self.trained_neg + 10.0))
        elif y >= 0.5 and self.trained_pos < self.trained_neg:
            eff_w = min(3.0, eff_w * min(2.0, (self.trained_neg + 10.0) / (self.trained_pos + 10.0)))
        err = (prob - y) * eff_w
        step = max(0.01, min(0.25, float(lr)))
        self.weights = (self.weights - step * (err * xn + l2 * self.weights)).astype(np.float32)
        new_bias = self.bias - step * err
        if y < 0.5 and self.trained_neg > self.trained_pos * 2:
            new_bias = max(-1.2, new_bias)
        self.bias = float(max(-3.0, min(3.0, new_bias)))
        w_norm = float(np.linalg.norm(self.weights))
        if w_norm > 4.0:
            self.weights = (self.weights * (4.0 / w_norm)).astype(np.float32)
        if y >= 0.5:
            self.trained_pos += 1
        else:
            self.trained_neg += 1
        self.dirty = True
        return float(self.predict_proba(x))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return blocked probabilities in `[0, 1]` for `(N, 16)` or `(16,)` feature arrays."""
        arr = np.asarray(X, dtype=np.float32)
        single = arr.ndim == 1
        if single:
            arr = arr.reshape(1, -1)
        xn = (arr - self.mean) / self.std
        logits = np.clip(xn @ self.weights + self.bias, -20.0, 20.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        return probs[0] if single else probs

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        y: np.ndarray,
        *,
        sample_weights: np.ndarray | None = None,
        l2: float = 0.15,
        lr: float = 0.25,
        epochs: int = 350,
        max_residual: float = 0.18,
    ) -> "SectorTraversabilityModel":
        """Fit standardized L2-regularized logistic regression via vectorized gradient descent."""
        Xf = np.asarray(X, dtype=np.float32)
        yf = np.asarray(y, dtype=np.float32).reshape(-1)
        n = len(yf)
        if n == 0 or Xf.shape != (n, FEATURE_DIM):
            raise ValueError(f"Expected X shape (N, {FEATURE_DIM}), got {Xf.shape}")
        sw = (
            np.asarray(sample_weights, dtype=np.float32).reshape(-1)
            if sample_weights is not None
            else np.ones(n, dtype=np.float32)
        )
        sw = sw / max(1e-6, float(sw.mean()))
        mean = Xf.mean(axis=0).astype(np.float32)
        std = Xf.std(axis=0).astype(np.float32)
        std = np.where(std < 1e-5, 1.0, std).astype(np.float32)
        Xn = (Xf - mean) / std

        w = np.zeros(FEATURE_DIM, dtype=np.float32)
        b = 0.0
        inv_n = 1.0 / max(1, n)
        for _ in range(epochs):
            logits = np.clip(Xn @ w + b, -20.0, 20.0)
            preds = 1.0 / (1.0 + np.exp(-logits))
            err = (preds - yf) * sw
            grad_w = (Xn.T @ err) * inv_n + l2 * w
            grad_b = float(err.sum()) * inv_n
            w -= lr * grad_w
            b -= lr * grad_b
        return cls(
            weights=w,
            bias=b,
            mean=mean,
            std=std,
            max_residual=max_residual,
            trained_pos=int((yf >= 0.5).sum()),
            trained_neg=int((yf < 0.5).sum()),
        )

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp.npz")
        np.savez(
            tmp,
            weights=self.weights,
            bias=np.asarray([self.bias], dtype=np.float32),
            mean=self.mean,
            std=self.std,
            max_residual=np.asarray([self.max_residual], dtype=np.float32),
            trained_pos=np.asarray([self.trained_pos], dtype=np.int32),
            trained_neg=np.asarray([self.trained_neg], dtype=np.int32),
        )
        os.replace(tmp, p)
        self.dirty = False

    @classmethod
    def load(cls, path: Path | str) -> "SectorTraversabilityModel":
        with np.load(Path(path), allow_pickle=False) as z:
            return cls(
                weights=z["weights"],
                bias=float(z["bias"][0]),
                mean=z["mean"],
                std=z["std"],
                max_residual=float(z["max_residual"][0]) if "max_residual" in z else 0.18,
                trained_pos=int(z["trained_pos"][0]) if "trained_pos" in z else 0,
                trained_neg=int(z["trained_neg"][0]) if "trained_neg" in z else 0,
            )


def train_and_validate(
    samples: Iterable[LabeledSectorSample],
    *,
    folds: int = 5,
    min_samples: int = 12,
    min_cv_accuracy: float = 0.72,
    control_frames: list[tuple[np.ndarray, bool]] | None = None,
    l2: float = 0.15,
) -> dict[str, Any]:
    """Train with stratified K-fold CV + optional control regression gate before accepting weights."""
    items = list(samples)
    n = len(items)
    pos = sum(1 for s in items if s.label >= 0.5)
    neg = n - pos
    if n < min_samples or pos < 3 or neg < 3:
        return {
            "accepted": False,
            "reason": f"insufficient_samples(n={n}, pos={pos}, neg={neg})",
            "samples": n,
            "positives": pos,
            "negatives": neg,
            "cv_accuracy": 0.0,
            "control_accuracy": None,
            "model": None,
        }

    X = np.asarray([s.features for s in items], dtype=np.float32)
    y = np.asarray([s.label for s in items], dtype=np.float32)
    sw = np.asarray([s.weight for s in items], dtype=np.float32)

    # Stratified fold assignment (deterministic, zero randomness)
    k = max(2, min(int(folds), pos, neg))
    fold_ids = np.zeros(n, dtype=np.int32)
    p_idx = [i for i in range(n) if y[i] >= 0.5]
    n_idx = [i for i in range(n) if y[i] < 0.5]
    for rank_i, idx in enumerate(p_idx):
        fold_ids[idx] = rank_i % k
    for rank_i, idx in enumerate(n_idx):
        fold_ids[idx] = rank_i % k

    correct = 0
    for f in range(k):
        tr = fold_ids != f
        va = fold_ids == f
        m_fold = SectorTraversabilityModel.fit(X[tr], y[tr], sample_weights=sw[tr], l2=l2)
        preds = (m_fold.predict_proba(X[va]) >= 0.5).astype(np.float32)
        correct += int((preds == y[va]).sum())
    cv_acc = round(correct / n, 4)

    full_model = SectorTraversabilityModel.fit(X, y, sample_weights=sw, l2=l2)

    ctrl_acc: float | None = None
    ctrl_ok = True
    if control_frames:
        c_hit = 0
        for frame, want_blocked in control_frames:
            sc = scan_forward_corridor(frame, learned_model=full_model)
            if bool(sc.center_blocked) == bool(want_blocked):
                c_hit += 1
        ctrl_acc = round(c_hit / len(control_frames), 4)
        ctrl_ok = ctrl_acc >= 0.85

    accepted = (cv_acc >= min_cv_accuracy) and ctrl_ok
    return {
        "accepted": accepted,
        "reason": "ok" if accepted else ("control_regression" if not ctrl_ok else "low_cv_accuracy"),
        "samples": n,
        "positives": pos,
        "negatives": neg,
        "folds": k,
        "cv_accuracy": cv_acc,
        "control_accuracy": ctrl_acc,
        "model": full_model if accepted else None,
    }
