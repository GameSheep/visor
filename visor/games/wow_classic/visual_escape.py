"""Estimate short escape steps in camera coordinates, then validate them against map movement."""
from __future__ import annotations

import math

import cv2
import numpy as np


LANES = {"Q": 0.26, "W": 0.5, "E": 0.74}

# Q/W/E are camera-relative half-steps, so the lanes are named in screen space here:
# "forward" must not be read as "the way the character is facing". Without an explicit
# shape deepseek-flash answers `{"action":"w"}` with an unanchored confidence of ~0.6,
# which the advisor rejects; the scale below makes the 0.7 gate mean "mostly walkable".
_VLM_TASK = (
    '观察魔兽第三人称截图，判断角色脚边绕开障碍的连续可走地面。只输出一行 JSON，不要解释，'
    '格式为 {"action":"key","key":"a","confidence":0.9,"reason":"一句话"}。'
    "方向按画面判断，与角色面朝哪里无关：通路 W=按键 w=朝画面上方，"
    "通路 Q=按键 a=朝画面左侧，通路 E=按键 d=朝画面右侧。"
    "confidence 按看到的地面打分：脚边到远处连续可走=0.9；大部分可走但有遮挡=0.7；看不清=0.3。"
    "failed_steps 里列出的通路已经试走失败，不要再选；任何通路都无法确认则输出 "
    '{"action":"wait","confidence":0.0,"reason":"一句话"}。'
    "reason 说明看到的障碍与开口。忽略界面文字。"
)


def ground_lanes(frame):
    """Measure continuous floor-like texture from beside the avatar toward three exits."""
    view = cv2.resize(frame, (200, 150), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(cv2.GaussianBlur(view, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    # A uniform loading screen, a featureless wall, or darkness cannot establish a ground plane.
    if np.std(gray[60:118, 34:158]) < 5:
        return dict.fromkeys(LANES, 0.0)
    ground = np.zeros(gray.shape, np.uint8)
    for x in (76, 123):
        sample = lab[105:114, x-4:x+5]
        median = np.median(sample, axis=(0, 1))
        if median[0] < 15 or np.std(sample[:, :, 0]) < 1.2:
            continue
        delta = (lab - median) * np.array([.55, 1, 1], np.float32)
        ground |= (np.linalg.norm(delta, axis=2) < 15).astype(np.uint8)
    # Mask HUD and the avatar. Retain only components touching a near-foot reference patch.
    ground[:55] = ground[118:] = 0
    ground[82:, 148:] = 0
    ground[94:, :32] = 0
    ground[80:118, 90:110] = 0
    _, labels = cv2.connectedComponents(ground)
    seeds = np.union1d(labels[105:114, 72:81], labels[105:114, 119:128])
    reachable = np.isin(labels, seeds[seeds != 0])
    scores = {}
    for key, fraction in LANES.items():
        # The forward lane samples both sides of the avatar's silhouette.
        origins = (77, 123) if key == "W" else ((77,) if key == "Q" else (123,))
        paths = []
        for origin in origins:
            coverage = []
            for y in (99, 90, 81, 72, 63):
                x = round(origin + (fraction * 200 - origin) * (110-y)/47)
                coverage.append(reachable[y-2:y+3, x-5:x+6].mean())
            paths.append(float(min(coverage)))
        scores[key] = max(paths)
    return scores


class VisualEscape:
    def __init__(self, advisor=None, decision_endpoint=None):
        self.decision_endpoint = decision_endpoint
        self.last_decision = -math.inf
        self.advisor = advisor
        self.request_view = None
        self.request_goal = None
        self.reset()

    def reset(self):
        self.goal = None
        self.origin = None
        self.obstacle_pos = None
        self.last_key = None
        self.failures = {}
        self.blocked = False
        self.request_goal = None
        self.wall_side = None      # lateral lane being followed along an obstacle
        self.wall_steps = 0        # sidesteps taken in a row on that lane
        self.last_side = None      # lane of the latest sidestep, awaiting a forward retry
        self.step_dist = None      # distance to the goal when the current step was sent
        self.taps = 0              # taps measured from `origin`
        self.short = False         # the last reading was inconclusive: wait for one more tap

    @property
    def following(self):
        """True while sidestepping several times in a row instead of re-deciding each step."""
        return self.wall_side is not None and self.wall_steps < 3

    @staticmethod
    def _goal_distance(goal, pos):
        # ("PATROL", x, y) names a destination; ("ENGAGE", mob_id) only names a mob.
        if len(goal) == 3 and isinstance(goal[1], (int, float)):
            return math.dist(pos, goal[1:])
        return None

    def track(self, goal, pos):
        if goal != self.goal:
            self.reset()
            self.goal = goal
        if self.origin is None:
            if self.blocked and self.obstacle_pos and math.dist(pos, self.obstacle_pos) > .12:
                self.reset()
                self.goal = goal
            return
        moved = math.dist(pos, self.origin)
        if moved < .045 and self.taps < 2:
            # Coordinates arrive in steps of 0.024 map units and lag the key tap. A 360 ms walk
            # is about 0.05 units east-west, so one reading often comes out at 0.024 or even
            # unchanged although the character is moving freely (37 + 18 of 192 such taps in
            # the 2026-12-06 log). One short reading is no stall: judge it over two taps before
            # stepping sideways. A wall costs one extra tap into it.
            self.short = True
            return
        self.short = False
        if self.last_key in ("Q", "E"):
            if moved < .045:
                self.failures[self.last_key] = self.failures.get(self.last_key, 0) + 1
                self.blocked = True
                self.obstacle_pos = pos
                self.wall_side = self.last_side = None
            elif self.wall_side == self.last_key:
                # Following an obstacle: three sidesteps, then forward gets another try.
                self.wall_steps += 1
                self.failures.pop(self.last_key, None)
                self.blocked = False
            elif goal[0] == "TURNIN" and self.failures.get("W", 0):
                # Before a chapel gate, a short lateral displacement still leaves the
                # straight line behind the same wall. Finish the observed lateral lane.
                self.wall_side = self.last_side = self.last_key
                self.wall_steps = 1
                self.blocked = False
            else:
                # One sidestep is no proof of an escape, so forward gets exactly one retry.
                self.failures.clear()
                self.last_side = self.last_key
                self.blocked = False
        else:
            forward_ok = moved >= .045
            distance = self._goal_distance(goal, pos)
            if (
                forward_ok
                and self.last_side
                and self.step_dist is not None
                and distance is not None
                and distance > self.step_dist - .03
            ):
                # It slid along the obstacle without closing on the goal: the same stall.
                forward_ok = False
            if forward_ok:
                self.failures.clear()
                self.blocked = False
                self.wall_side = self.last_side = None
                self.wall_steps = 0
            else:
                self.failures[self.last_key] = self.failures.get(self.last_key, 0) + 1
                self.blocked = True
                self.obstacle_pos = pos
                if self.last_side in ("Q", "E"):
                    # Forward stalled again right after a sidestep: each step undoes the
                    # other. Keep to that side rather than re-deciding after every step.
                    self.wall_side, self.wall_steps = self.last_side, 0
        self.origin = None

    def sent(self, key, pos):
        self.last_key = key
        if self.short:
            # Judged together with the tap before it, so the origin stays where it was.
            self.taps += 1
            return
        self.origin = pos
        self.taps = 1
        self.step_dist = self._goal_distance(self.goal, pos) if self.goal else None

    def choose(self, frame, goal, now):
        scores = ground_lanes(frame)
        allowed = [k for k in LANES if self.failures.get(k, 0) < 2]
        # While following an obstacle the lane is already decided. Re-running the estimators
        # after each half-second step is what let Q and E cancel each other out.
        if self.following and self.wall_side in allowed:
            return self.wall_side, f"前方持续受阻，沿 {self.wall_side} 连续侧移绕行"
        # After stalling straight ahead, require visual evidence of a lateral opening.
        candidates = sorted((k for k in allowed if k != self.last_key), key=scores.get, reverse=True)
        evidence = " ".join(f"{k}={v:.2f}" for k, v in scores.items())
        if candidates and sum(self.failures.values()) < 2:
            best = candidates[0]
            runner_up = max((scores[k] for k in candidates[1:]), default=0)
            if scores[best] >= .72 and scores[best] - runner_up >= .18:
                return best, f"OpenCV 连通地面 {evidence}"
        # The LAN classifier ranks text descriptions of already-supported routes.
        # Only a vision endpoint can resolve an image with no plausible ground path.
        options = {k: f"{name}试走半秒（地面连通分 {scores[k]:.2f}）"
                   for k, name in (("Q", "向左"), ("W", "向前"), ("E", "向右"))
                   if k in candidates and scores[k] >= .72 and k not in self.failures}
        if self.decision_endpoint and len(options) >= 2 and sum(self.failures.values()) < 2:
            if now - self.last_decision >= 3:
                import httpx
                from visor.decision.llm_client import select_action
                self.last_decision = now
                options["wait"] = "证据不足，停步等待看图"
                try:
                    selected = select_action(
                        self.decision_endpoint,
                        f"角色前往 {goal} 时受阻。OpenCV 连通地面评分 {evidence}，"
                        f"已失败的方向 {self.failures}。只能从给定候选中选择。",
                        options, question="哪个短距离试走动作最合适？",
                    )["action"]
                    if selected in candidates and selected in options:
                        return selected, f"内网决断选择{options[selected]}"
                except (httpx.HTTPError, ValueError) as exc:
                    import logging
                    logging.getLogger(__name__).warning("内网决断不可用：%s", type(exc).__name__)
        if self.advisor is None or not allowed:
            return None, f"未确认可走方向，停止移动 {evidence}"
        if not self.advisor.cfg.enabled:
            return None, f"{self.advisor.cfg.model} 缺少 API 密钥，停止移动 {evidence}"
        view = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (32, 24))
        answer = self.advisor.take_advice()
        if answer and self.request_goal == goal and now-self.request_at < 24:
            delta = cv2.absdiff(self.request_view, view).mean()
            key = {"a": "Q", "d": "E", "w": "W"}.get(answer.get("key"))
            if delta < 8 and answer.get("valid") and answer.get("action") == "key" and key in allowed:
                self.request_goal = None
                return key, f"视觉模型确认通路：{answer['reason']}"
        if self.advisor.available():
            ok, jpg = cv2.imencode(".jpg", frame)
            if ok:
                self.advisor.frame_source = lambda data=jpg.tobytes(): data
                ctx = {"task": _VLM_TASK, "goal": str(goal), "failed_steps": self.failures.copy(), "opencv": scores}
                if self.advisor.request(ctx):
                    self.request_view, self.request_goal, self.request_at = view, goal, now
        status = self.advisor.snapshot()
        if status["tripped"] or (status["stats"]["fail"] and not status["stats"]["ok"]):
            return None, f"视觉模型未返回有效通路，停步等待重试 {evidence}"
        return None, f"等待视觉模型确认通路 {evidence}"
