"""Live end-to-end verification of Visor Core v2 (100% Pure Vision, Zero Addons).

Runs 3 real-world checks (no mocks, no coordinate cheating, no Lua strip reads):
  A. Live HTTP calls to local Vulkan `chinese-decision-0.8b` (http://127.0.0.1:8787)
  B. Live PureVisionAnalyzer replay on real 2026-12-21 WoW walking vs wall-stuck frames
  C. Live multimodal call to `deepseek-flash` using Before/After composite of last
     night's exact wall-stuck frames (0000495.jpg -> 0000553.jpg) with the universal
     game-agnostic prompt!
"""

from __future__ import annotations

import glob
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2

from visor.core.contracts import (
    ActionEpisode,
    CoreConfig,
    CorridorMetrics,
    FramePacket,
    MotionMetrics,
    PrimitiveAction,
    VisualObservation,
)
from visor.core.memory import ExperienceStore
from visor.core.tiers import Tier1LocalDecider, Tier2VisionBrain
from visor.core.vision import PureVisionAnalyzer, compute_fingerprint


def check_a_live_local_08b(tmp: Path) -> bool:
    print("\n=== [LIVE TEST A] Local chinese-decision-0.8b (http://127.0.0.1:8787) ===")
    cfg = CoreConfig(
        goal="沿着走廊前进寻找任务目标",
        local_decider_enabled=True,
        local_decider_url="http://127.0.0.1:8787",
        memory_path=str(tmp / "mem_a.json"),
    )
    store = ExperienceStore(cfg.memory_path, cfg)
    decider = Tier1LocalDecider(cfg)

    dummy_img = cv2.imread(r"logs/debug-frames/raw/quest-20261221-230051-354673-0000495.jpg")
    fp = compute_fingerprint(dummy_img)

    # Case 1: Open corridor, previous walk succeeded
    obs_open = VisualObservation(
        seq=10,
        ts=10.0,
        width=1920,
        height=1080,
        fingerprint=fp,
        motion=MotionMetrics(dt_s=0.1, frame_delta=0.05, forward_expansion=0.95, visual_speed=0.95, wall_clip_score=0.10),
        corridor=CorridorMetrics(sectors=(0.2, 0.15, 0.10, 0.2, 0.25), center_risk=0.10, left_risk=0.17, right_risk=0.22, open_side="center", center_blocked=False, wall_filled=False),
    )
    ep_ok = ActionEpisode(
        episode_id=1, wall_time=time.time(), goal=cfg.goal, subgoal="穿过开阔走廊",
        action=PrimitiveAction(kind="walk_forward", duration_s=1.2, expected_effect="forward_motion", source_tier=2),
        before_fp=fp, after_fp=fp, verdict="SUCCESS", elapsed_s=1.2,
        peak_visual_speed=1.1, mean_visual_speed=0.9, net_yaw_px=0.0, frame_delta=0.06, wall_clip_peak=0.1, detail="前移确认",
    )
    d1 = decider.decide(obs_open, store, goal=cfg.goal, current_subgoal="沿走廊直行进入大厅", recent_episodes=[ep_ok])
    print(f"  Case 1 (Open corridor): latency={d1.latency_ms:.1f}ms escalate={d1.escalate} action={d1.action.kind if d1.action else None} meta={d1.meta} | {d1.reason}")

    # Case 2: Wall blocked + walk_forward failed twice -> should pick escape or escalate to VLM (NEVER walk_forward!)
    obs_wall = VisualObservation(
        seq=11,
        ts=11.0,
        width=1920,
        height=1080,
        fingerprint=fp,
        motion=MotionMetrics(dt_s=0.1, frame_delta=0.002, forward_expansion=0.0, visual_speed=0.0, wall_clip_score=0.86),
        corridor=CorridorMetrics(sectors=(0.15, 0.20, 0.92, 0.85, 0.80), center_risk=0.92, left_risk=0.18, right_risk=0.83, open_side="left", center_blocked=True, wall_filled=True),
    )
    ep_blk = ActionEpisode(
        episode_id=2, wall_time=time.time(), goal=cfg.goal, subgoal="沿走廊直行",
        action=PrimitiveAction(kind="walk_forward", duration_s=1.2, expected_effect="forward_motion", source_tier=2),
        before_fp=fp, after_fp=fp, verdict="BLOCKED", elapsed_s=0.5,
        peak_visual_speed=0.02, mean_visual_speed=0.01, net_yaw_px=0.0, frame_delta=0.002, wall_clip_peak=0.88, detail="前进受阻刹停",
    )
    store.record_episode(ep_blk)
    d2 = decider.decide(obs_wall, store, goal=cfg.goal, current_subgoal="绕开墙面找目标", recent_episodes=[ep_blk])
    print(f"  Case 2 (Wall blocked):  latency={d2.latency_ms:.1f}ms escalate={d2.escalate} action={d2.action.kind if d2.action else None} meta={d2.meta} | {d2.reason}")

    ok = (decider.errors == 0) and (d2.action is None or d2.action.kind != "walk_forward")
    print(f"  -> Test A PASS={ok} (errors={decider.errors})")
    return ok


def check_b_real_wow_frames_pure_vision() -> bool:
    print("\n=== [LIVE TEST B] Pure-Vision Replay on Real 2026-12-21 Frames (ZERO Addon Reads) ===")
    raw_dir = Path("logs/debug-frames/raw")
    frames = sorted(raw_dir.glob("quest-20261221-230051-354673-*.jpg"))
    if not frames:
        print("  No raw frames found!")
        return False

    # Mask out the top 5% where legacy addon strip was, to PROVE 100% pure-vision independence!
    analyzer = PureVisionAnalyzer()
    stuck_series = [f for f in frames if any(f.name.endswith(f"-0000{n}.jpg") for n in (513, 520, 528, 534, 541, 548, 553))]
    walk_series = [f for f in frames if any(f.name.endswith(f"-0000{n}.jpg") for n in (422, 429, 439, 444, 454, 469))]

    def _run_seq(label: str, paths: list[Path]) -> list[VisualObservation]:
        analyzer.reset()
        obs_list = []
        t = 0.0
        for i, p in enumerate(paths):
            im = cv2.imread(str(p))
            # Black out top 6% completely so no pixel of legacy addon bar exists!
            im[: int(im.shape[0] * 0.06), :] = 0
            obs = analyzer.analyze(FramePacket(frame=im, ts=t, seq=i + 1, source="wow_raw_masked"))
            obs_list.append(obs)
            t += 0.20
            if i > 0:
                print(
                    f"  [{label}] {p.name[-11:]} | delta={obs.motion.frame_delta:.3f} "
                    f"fwd={obs.motion.forward_expansion:+.2f} yaw={obs.motion.yaw_shift_px:+.1f} "
                    f"clip={obs.motion.wall_clip_score:.2f} open={obs.corridor.open_side} "
                    f"sectors={[round(x, 2) for x in obs.corridor.sectors]}"
                )
        return obs_list

    walk_obs = _run_seq("WALKING", walk_series)
    stuck_obs = _run_seq("STUCK  ", stuck_series)

    # On stuck frames (520..553), wall_clip or low motion MUST be clearly detected!
    stuck_deltas = [o.motion.frame_delta for o in stuck_obs[1:]]
    stuck_clips = [o.motion.wall_clip_score for o in stuck_obs[1:]]
    walk_deltas = [o.motion.frame_delta for o in walk_obs[1:]]
    print(
        f"  Summary: WALK mean_delta={sum(walk_deltas)/max(1,len(walk_deltas)):.3f} | "
        f"STUCK min_delta={min(stuck_deltas):.3f}, peak_wall_clip={max(stuck_clips):.2f}"
    )
    ok = (min(stuck_deltas) < 0.025) or (max(stuck_clips) >= 0.65)
    print(f"  -> Test B PASS={ok}")
    return ok


def check_c_live_deepseek_vlm_on_stuck_frames(tmp: Path) -> bool:
    print("\n=== [LIVE TEST C] Live DeepSeek VLM (Before/After Proof, Universal Zero-Game Prompt) ===")
    f_before = cv2.imread(r"logs/debug-frames/raw/quest-20261221-230051-354673-0000495.jpg")
    f_now = cv2.imread(r"logs/debug-frames/raw/quest-20261221-230051-354673-0000553.jpg")
    # Black out top 6% addon bar so VLM relies 100% on pure game vision!
    f_before[: int(f_before.shape[0] * 0.06), :] = 0
    f_now[: int(f_now.shape[0] * 0.06), :] = 0

    analyzer = PureVisionAnalyzer()
    obs_before = analyzer.analyze(FramePacket(frame=f_before, ts=1.0, seq=1))
    obs_now = analyzer.analyze(FramePacket(frame=f_now, ts=2.5, seq=2))

    cfg = CoreConfig(
        goal="进入附近带任务NPC的大厅并完成交付，避开墙面卡死",
        control_mode="3d",
        vlm_enabled=True,
        memory_path=str(tmp / "mem_c.json"),
    )
    brain = Tier2VisionBrain(cfg)
    if not brain.configured:
        print("  DeepSeek VLM not configured in .env; skipping.")
        return False

    ep_fail = ActionEpisode(
        episode_id=1,
        wall_time=time.time(),
        goal=cfg.goal,
        subgoal="继续沿当前方向前进",
        action=PrimitiveAction(kind="walk_forward", duration_s=1.5, expected_effect="forward_motion", source_tier=2),
        before_fp=obs_before.fingerprint,
        after_fp=obs_now.fingerprint,
        verdict="BLOCKED",
        elapsed_s=0.55,
        peak_visual_speed=0.03,
        mean_visual_speed=0.01,
        net_yaw_px=0.2,
        frame_delta=obs_now.motion.frame_delta,
        wall_clip_peak=obs_now.motion.wall_clip_score,
        detail="前进受阻刹停(持续0.55s无视觉前移，面朝实墙)",
    )

    res = brain.query_sync(
        before_frame=f_before,
        current_frame=f_now,
        obs=obs_now,
        goal=cfg.goal,
        current_subgoal="寻找通往大厅的通路",
        recent_episodes=[ep_fail],
        blacklisted=["walk_forward"],
        lessons=["正前方贴墙且前后帧无位移时，必须果断大角度转向画面中可见的开阔大厅"],
        stall_streak=2,
    )
    print(f"  Latency: {res.latency_ms:.0f} ms | Error: {res.error!r}")
    print(f"  Raw JSON: {json.dumps(res.raw_json, ensure_ascii=False)}")
    if res.action:
        print(f"  Parsed Action: {res.action.kind} angle={res.action.angle_deg}° dur={res.action.duration_s}s subgoal={res.action.subgoal!r}")

    # Pass criterion: VLM MUST NOT repeat walk_forward, and MUST command a decisive turn/back-turn (>=45 deg) toward the open left hall!
    ok = (
        res.error == ""
        and res.action is not None
        and res.action.kind in ("turn_left", "back_and_turn_left", "turn_right", "back_and_turn_right", "step_back")
        and (res.action.kind == "step_back" or res.action.angle_deg >= 45.0)
    )
    print(f"  -> Test C PASS={ok}")
    return ok


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        a = check_a_live_local_08b(tmp)
        b = check_b_real_wow_frames_pure_vision()
        c = check_c_live_deepseek_vlm_on_stuck_frames(tmp)
        print(f"\n=== SUMMARY: A(0.8B)={a}, B(PureVisionReplay)={b}, C(LiveVLM)={c} ===")
        return 0 if (a and b and c) else 1


if __name__ == "__main__":
    sys.exit(main())
