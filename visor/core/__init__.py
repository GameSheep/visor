"""Visor Core v2 — 100% Pure-Vision, Addon-Free, 3-Tier Autonomous Kernel.

Hard architectural boundaries (enforced by tests):
  1. Perception consumes ONLY raw BGR pixel frames (screen / USB camera / video).
     Zero game addons, zero pixel strips, zero memory reads, zero UIA/cursor cheats.
  2. Actuation emits ONLY pure HID-compatible keyboard & mouse primitives.
  3. Every movement/action passes through ONE unified, unbypassable visual verifier
     (Action -> Expected Visual Effect -> Actual Visual Outcome).
  4. Three clear cognitive tiers:
       - Tier 0: Pure-vision reflex guard + verified habit replay (<5ms CPU)
       - Tier 1: Local 0.8B calibrated decision model (~145ms Vulkan/CPU, async)
       - Tier 2: Cloud multimodal VLM with Before/After visual proof (~1-2s, async)
"""

from .contracts import (
    ActionEpisode,
    ActionVerdict,
    AnomalyKind,
    BehaviorBias,
    ControlMode,
    CoreConfig,
    CorridorMetrics,
    ExpectedEffect,
    FramePacket,
    MotionMetrics,
    PrimitiveAction,
    RhythmSnapshot,
    StrategyDirective,
    TierDecision,
    VisualFingerprint,
    VisualObservation,
)

__all__ = [
    "ActionEpisode",
    "ActionVerdict",
    "AnomalyKind",
    "BehaviorBias",
    "ControlMode",
    "CoreConfig",
    "CorridorMetrics",
    "ExpectedEffect",
    "FramePacket",
    "MotionMetrics",
    "PrimitiveAction",
    "RhythmSnapshot",
    "StrategyDirective",
    "TierDecision",
    "VisualFingerprint",
    "VisualObservation",
]
