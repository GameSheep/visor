"""把 `config.yaml` 里的 `fastloop:` 段翻译成快环对象。"""

from __future__ import annotations

from ..config import FastLoopConfig
from .controller import SteerConfig, SteerController
from .plant import SteerPlant
from .recovery import RecoveryConfig


def plant_from_config(cfg: FastLoopConfig) -> SteerPlant:
    p = cfg.plant
    return SteerPlant(
        gain_rad_per_s=p.gain_rad_per_s,
        ref_speed=p.ref_speed,
        speed_exponent=p.speed_exponent,
        dead_ms=p.dead_ms,
        max_hold_ms=p.max_hold_ms,
    )


def controller_from_config(cfg: FastLoopConfig) -> SteerController:
    c = cfg.controller
    return SteerController(plant_from_config(cfg), SteerConfig(
        kp=c.kp, kd=c.kd, kff=c.kff, k_heading=c.k_heading,
        max_yaw_rate=c.max_yaw_rate, slew_rate=c.slew_rate,
        error_lpf=c.error_lpf, deadband=c.deadband,
        min_delta_yaw=c.min_delta_yaw, min_confidence=c.min_confidence,
        max_hold_ms=c.max_hold_ms,
        left_key=cfg.left_key, right_key=cfg.right_key,
    ))


def recovery_from_config(cfg: FastLoopConfig) -> RecoveryConfig:
    r = cfg.recovery
    return RecoveryConfig(
        enabled=r.enabled,
        brake_key=r.brake_key,
        reverse_key=r.reverse_key,
        reset_key=r.reset_key,
        steer_left_key=cfg.left_key,
        steer_right_key=cfg.right_key,
        brake_ms=r.brake_ms,
        reverse_ms=r.reverse_ms,
        steer_ms=r.steer_ms,
        settle_s=r.settle_s,
        reset_ms=r.reset_ms,
        cooldown_s=r.cooldown_s,
        max_cycles=r.max_cycles,
    )
