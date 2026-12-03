"""近场路面闭环测试：车与路面的关系才是方向盘的依据，小地图只做前瞻。

这些测试用合成第一人称画面（沙地上的浅色路面）把「感知 → 控制 → 运动」真的闭环跑起来，
所以它检查的是行为，而不只是某个函数的返回值：

  * 车偏到路面上某个位置，测出来的横向偏差必须跟着单调变化；
  * 已经开出路面，必须在**一帧**内被发现（上一版要 1~2 秒才反应过来）；
  * 从出界状态回到路面上并稳住，不许来回甩；
  * 直道就该直着跑，不许一帧一帧地点方向。
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from visor.games.navigation import ProjectedLoop
from visor.games.supertuxkart.driver import surface_from_perception
from visor.games.supertuxkart.roadtrack import RoadSurfaceTracker, surface_steer
from visor.stk_driver import (
    DEFAULT_STK_PARAMS,
    STKCerebellumController,
    STKPerception,
    STKVisionAnalyzer,
)

ROAD_BGR = (165, 165, 165)
OFFROAD_BGR = (40, 145, 45)


F_PX = 554.0   # 640x480 下 ~60° 水平视场


def render_frame(x_px: float = 0.0, heading_deg: float = 0.0, *, seed: int = 0) -> np.ndarray:
    """640x480 第一人称画面：一条浅色路面，横向偏移 `x_px`、车头偏角 `heading_deg`。

    用真实透视画：远处收敛到灭点。车头一歪，灭点整体横移；车只是横向偏了，灭点不动
    —— 所以"车头是正的但不在路中间"不会被误读成一个弯。
    """
    img = np.full((480, 640, 3), OFFROAD_BGR, dtype=np.uint8)
    img[0:196] = (150, 170, 190)  # 天空
    vp = 320.0 - F_PX * math.tan(math.radians(heading_deg))
    x_near = 320.0 - x_px
    for y in range(196, 480, 2):
        t = (y - 196) / 284.0
        cx = vp + (x_near - vp) * t
        half = 4.0 + t * 200.0
        shade = 165 if ((y + seed * 7) // 18) % 2 == 0 else 152
        x1, x2 = int(max(0, cx - half)), int(min(640, cx + half))
        if x2 > x1:
            img[y:y + 2, x1:x2] = (shade, shade + 8, shade + 12)
    return img


def _analyze(analyzer: STKVisionAnalyzer, x_px: float, heading_deg: float, t: float, seed: int = 0):
    return analyzer.analyze(render_frame(x_px, heading_deg, seed=seed), now_mono=t)


class _KartSim:
    """极简自行车模型：方向键 → 车头角速度 → 横向位移。"""

    YAW_RATE = 1.55       # rad/s at full lock
    PX_PER_M = 12.0
    SPEED = 6.0
    SELF_CENTER = 0.9     # 松开方向后车头自然回正的速率（1/s）

    def __init__(self, x_px: float = 0.0, heading_deg: float = 0.0) -> None:
        # x > 0 = 车在路面右侧（px，按画面最底那一行折算）。
        self.x = float(x_px)
        self.heading = math.radians(heading_deg)

    def step(self, keys: set[str], dt: float) -> None:
        steer = (1.0 if "RIGHT" in keys else 0.0) - (1.0 if "LEFT" in keys else 0.0)
        self.heading += steer * self.YAW_RATE * dt
        if not steer:
            self.heading *= math.exp(-self.SELF_CENTER * dt)
        self.heading = max(-0.55, min(0.55, self.heading))
        self.x += self.SPEED * math.sin(self.heading) * self.PX_PER_M * dt


def test_lateral_offset_is_measured_monotonically_from_the_camera():
    tracker = RoadSurfaceTracker()
    tracker.seed_from_color((173, 128, 128))  # 已经学会了路面颜色（居中时学到的）
    readings = []
    for dx in (0, 35, 70, 110, -35, -70, -110):
        tracker.reset()
        tracker.seed_from_color((173, 128, 128))
        surf = None
        for _ in range(3):
            surf = tracker.update(render_frame(dx))
        assert surf is not None and surf.ok
        readings.append((dx, surf.lat))

    assert abs(readings[0][1]) < 0.10, f"居中时不该有偏差：{readings}"
    assert readings[1][1] < -0.10 and readings[2][1] < readings[1][1] and readings[3][1] < readings[2][1]
    assert readings[4][1] > 0.10 and readings[5][1] > readings[4][1] and readings[6][1] > readings[5][1]
    # 车偏到路面右边 → 路面就在车的左边 → 要往左打（lat < 0）
    for dx, lat in readings:
        if abs(lat) > 0.15:
            assert (lat > 0) == (dx < 0)


def test_road_bend_shows_up_as_road_heading_not_as_offset():
    tracker = RoadSurfaceTracker()
    tracker.seed_from_color((173, 128, 128))
    straight = tracker.update(render_frame(0, 0))
    tracker.reset()
    tracker.seed_from_color((173, 128, 128))
    for _ in range(3):
        left = tracker.update(render_frame(0, 12))
    tracker.reset()
    tracker.seed_from_color((173, 128, 128))
    for _ in range(3):
        right = tracker.update(render_frame(0, -12))

    assert abs(straight.heading_deg) < 3.0, straight.heading_deg
    assert left.heading_deg < -6.0, "车头相对路面偏右，路面看上去往左收，朝向应为负"
    assert right.heading_deg > 6.0


def test_leaving_the_road_is_detected_in_a_single_frame():
    """上一版要靠小地图 1px 量级的偏移累计 1~2 秒；现在必须一帧就报出来。"""
    tracker = RoadSurfaceTracker()
    tracker.seed_from_color((173, 128, 128))
    on = tracker.update(render_frame(10))
    assert on.on_road

    off = tracker.update(render_frame(260))   # 整车已经压到路面外
    assert not off.on_road, "开出路面必须当帧发现"
    assert off.lat < -1.0, "车在路面右边，横向偏差应当是负的"
    err, _corner = surface_steer(off)
    assert err < -0.4, "路面在左边，就应该往左打回去"


def _keys_from_err(err: float, *, dead: float = 0.10) -> set[str]:
    """把视觉误差直接变成方向盘输入 —— 绕开控制器，专门验"感知→运动"这条链本身。"""
    if err > dead:
        return {"RIGHT", "UP"}
    if err < -dead:
        return {"LEFT", "UP"}
    return {"UP"}


def test_closed_loop_returns_to_the_road_and_stays_inside():
    """感知闭环：只喂视觉误差也能把车收回路面，并且第一帧就开始回正。

    这条链和控制器里那个开关无关 —— 它证明的是"如果让视觉开车，它开不开得回来"。
    开关关着的时候它照样跑，等换成几何检测重新打开时，这就是验收标准。
    """
    analyzer = STKVisionAnalyzer()
    # 比赛开局车在赛道中间，路面颜色早就在那时学好了（真实跑车就是这条路径）。
    analyzer.surface.seed_from_color((173, 128, 128))
    start_x = 240.0
    sim = _KartSim(x_px=start_x)   # 开局大半个车身在路外
    dt = 1.0 / 25.0
    first_correction = None
    idle_while_off = 0
    prev_x = sim.x
    for tick in range(170):
        t = 1.0 + tick * dt
        perc = _analyze(analyzer, sim.x, math.degrees(sim.heading), t, seed=tick)
        if not perc.surface_ok:
            sim.step({"UP"}, dt)
            continue
        err, _corner = surface_steer(surface_from_perception(perc))
        keys = _keys_from_err(err)
        sim.step(keys, dt)
        if first_correction is None and abs(sim.x) < abs(prev_x) - 0.4:
            first_correction = tick
        prev_x = sim.x
        if abs(sim.x) > start_x * 0.80 and not ({"LEFT", "RIGHT"} & keys):
            idle_while_off += 1

    # 关键指标是"反应"，不是"挪过去要多久"：第一帧就知道出界，两三帧内就得往回打。
    assert first_correction is not None and first_correction <= 3, (
        f"出界后必须立刻回正（上一版要 1~2 秒），实际第 {first_correction} 帧才开始修正")
    assert idle_while_off <= 0.60 * 45, f"还没回到路面就不能频繁松方向盘，实际空了 {idle_while_off} 帧"
    assert sim.x < start_x * 0.45, f"应该明显往路面收回，最后 x={sim.x:.0f}px（起点 {start_x:.0f}px）"


def test_closed_loop_holds_a_straight_line_instead_of_sawing():
    analyzer = STKVisionAnalyzer()
    analyzer.surface.seed_from_color((173, 128, 128))
    sim = _KartSim(x_px=0.0, heading_deg=0.0)
    dt = 1.0 / 25.0
    flips = 0
    prev_dir = None
    max_dev = 0.0
    for tick in range(120):
        t = 1.0 + tick * dt
        perc = _analyze(analyzer, sim.x, math.degrees(sim.heading), t, seed=tick)
        err, _corner = surface_steer(surface_from_perception(perc))
        keys = _keys_from_err(err)
        sim.step(keys, dt)
        direction = "R" if "RIGHT" in keys else ("L" if "LEFT" in keys else prev_dir)
        if direction and prev_dir and direction != prev_dir:
            flips += 1
        prev_dir = direction
        max_dev = max(max_dev, abs(sim.x))

    assert max_dev < 26.0, f"直道上横向漂移过大：{max_dev:.0f}px"
    assert flips <= 8, f"直道上不该来回点方向，方向反转 {flips} 次"


def test_the_surface_fusion_rule_is_kept_but_switched_off():
    """融合规则本身还在（`_surface_route_mix`），但方向盘现在不听它的。

    为什么关掉：sandtrack 上路面和沙丘的颜色几乎重叠（路面 L≈195~211 / S≈82~107，
    向阳沙丘 L≈219 / S≈38 比路还亮，背光沙丘 L≈115~134），纯颜色分割没办法稳定区分，
    开着它反而比纯小地图更容易把车带出赛道。规则留着，等换成路缘几何检测再打开。
    """
    import visor.games.supertuxkart.driver as driver_mod

    assert driver_mod.SURFACE_STEERING_ENABLED is False

    ctrl = STKCerebellumController(DEFAULT_STK_PARAMS)
    # 车正正地压在路面中间，小地图却说"往右打 35°"：规则本身认为眼睛该赢。
    centered = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_steer_deg=35.0, map_bend_deg=8.0, map_speed_px=8.0,
        surface_ok=True, surface_conf=0.8, surface_on_road=True,
        surface_lat=0.02, surface_heading_deg=1.0,
    )
    err, _corner = ctrl._surface_route_mix(centered, 0.88 * math.tanh(35.0 / 58.0), map_angle=35.0)
    assert abs(err) <= 0.12, f"车在路中间就不该跟着小地图打方向，err={err:+.2f}"

    # 反过来：小地图说正中，但车已经偏到路面右边，规则要求往左收。
    drifted = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_steer_deg=0.0, map_bend_deg=0.0, map_speed_px=8.0,
        surface_ok=True, surface_conf=0.8, surface_on_road=True,
        surface_lat=-0.85, surface_heading_deg=-6.0,
    )
    err_drift, _c = ctrl._surface_route_mix(drifted, 0.0, map_angle=0.0)
    assert err_drift < -0.35, f"车在路面右边就应该往左收，err={err_drift:+.2f}"

    # 小地图唯一直接改方向的地方：弯道前瞻。允许提前一点点倾进去，但不能变成满舵。
    bend = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_steer_deg=45.0, map_bend_deg=55.0, map_speed_px=8.0,
        surface_ok=True, surface_conf=0.8, surface_on_road=True,
        surface_lat=0.0, surface_heading_deg=0.0,
    )
    err_bend, _c = ctrl._surface_route_mix(bend, 0.88 * math.tanh(45.0 / 58.0), map_angle=45.0)
    assert 0.05 < err_bend < 0.40, f"直路面上遇到前方大弯，只该轻轻提前，err={err_bend:+.2f}"


def test_surface_is_detected_immediately_but_does_not_move_the_wheel_yet():
    """感知层仍然当帧就知道"车出路面了"，但方向盘这一版不采纳它（只观测）。"""
    p = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_steer_deg=-10.0, map_bend_deg=0.0, map_speed_px=5.0,
        surface_ok=True, surface_conf=0.8, surface_on_road=False,
        surface_lat=1.9, surface_edge_px=45.0,
    )
    # 感知层：当帧就要判出来，并且方向正确（这是"1~2 秒才反应"的正解，留着备用）。
    err, _corner = surface_steer(surface_from_perception(p))
    assert err > 0.4, f"车已经出路面、路面在右边，感知层必须给出往右的强信号，err={err:+.2f}"

    # 控制层：这一版方向盘不听视觉，所以不能被它带偏。
    ctrl = STKCerebellumController(DEFAULT_STK_PARAMS)
    keys = ctrl.decide_keys(p, tick_idx=0, now_mono=1.0, allow_letter_keys=False)
    assert "RIGHT" not in keys, "视觉只观测时不该擅自打方向"


def test_road_colour_model_survives_the_black_loading_screen():
    """开局那几帧是读盘黑屏，自举机会不能全耗在它们身上。

    上一版把自举锁在"开局三帧"和"小地图确认居中"两个条件后面，而开局三帧正好是黑屏，
    于是实战里 150 秒一整场 `sconf` 恒为 0 —— 视觉等于不存在，车又退回只看小地图。
    真正的门应该是"这一帧里有没有路面"，不是"这是第几帧"。
    """
    analyzer = STKVisionAnalyzer()
    black = np.zeros((480, 640, 3), dtype=np.uint8)
    for i in range(15):                      # 读盘 + 倒计时，全都是黑的
        perc = analyzer.analyze(black, now_mono=0.08 * i)
        assert not perc.surface_booted, "黑屏上不该学到任何路面颜色"
        assert perc.surface_conf == 0.0

    # 画面来了，车正正压在路中间：连续几帧都指向同一种"像路"的颜色就该收下，
    # 但不能等到天荒地老 —— 开局三帧内必须学会，否则前几秒还是在盲开。
    booted_at = None
    for i in range(3):
        perc = analyzer.analyze(render_frame(0.0, seed=i), now_mono=2.0 + 0.04 * i)
        if perc.surface_booted:
            booted_at = i
            break
    assert booted_at is not None, "黑屏结束后三帧内必须自举，否则整场都没有视觉"
    assert perc.surface_ok and perc.surface_conf >= 0.32
    assert abs(perc.surface_lat) < 0.25


def test_a_sand_plain_is_never_accepted_as_the_road():
    """整片沙地上"什么都像路面"时，宁可承认看不见路，也不能学出一个全匹配的模型。"""
    tracker = RoadSurfaceTracker()
    rng = np.random.default_rng(3)
    sand = np.full((480, 640, 3), (128, 178, 198), dtype=np.uint8)
    sand = np.clip(sand + rng.integers(-9, 9, sand.shape), 0, 255).astype(np.uint8)
    surf = None
    for _ in range(8):
        surf = tracker.update(sand)
    assert surf is not None
    assert surf.conf < 0.32, f"满屏匹配不是路，可信度必须低，实际 {surf.conf:.2f}"


def test_water_is_never_learned_as_the_road():
    """沙道上有一大片青绿色的水塘，又宽又居中，跟"路面"长得一模一样。

    上一版就是在这种帧上自举成功的（conf 0.98、lat −0.01），于是整场都在"回水里"。
    水在任何赛道上都不是可行驶路面，必须在分割阶段就排除掉。
    """
    tracker = RoadSurfaceTracker()
    rng = np.random.default_rng(7)
    water = np.full((480, 640, 3), (168, 146, 52), dtype=np.uint8)   # 青绿色的水
    water = np.clip(water + rng.integers(-7, 7, water.shape), 0, 255).astype(np.uint8)
    surf = None
    for i in range(6):
        surf = tracker.update(water, map_centered=True)
        assert not tracker.booted, f"第 {i} 帧把水学成了路面"
    assert surf is not None and surf.conf < 0.32


def test_a_phantom_map_offset_is_damped_but_a_real_one_is_followed():
    """开局的小地图投影还没收敛时，会报出"车偏了 10 条赛道宽"这种一帧蹦出来的幽灵读数。

    上一轮的做法是：`|off| > 3.5` 就把方向交给旧走廊检测器的 `road_dir_deg`，或者把转角
    砍到 ±14°。两个都错得很具体 —— `road_dir_deg` 在沙道上有一半的帧和路线反向，砍到
    ±14° 则是在"偏得最远"的时候几乎不打方向，车 12 秒从偏 1 条赛道宽漂到 10 条宽。

    正确的区分不是"偏多少"，而是"是不是一帧蹦出来的"：
      * 一帧从 0 跳到 10、下一帧又消失 → 只兑现不到一半，并迅速回落到路线真正的意思；
      * 逐帧累积出来（0.99 → 1.70 → 1.98 → 2.34 …）→ 完整采纳，方向绝不反转。
    """
    ctrl = STKCerebellumController(DEFAULT_STK_PARAMS)

    def _frame(off, steer, *, road_dir=+39.0):
        return STKPerception(
            map_detected=True, map_valid=True, map_route_valid=True,
            map_steer_deg=steer, map_off_track_px=off, map_rejoin_deg=steer,
            map_bend_deg=-30.0, map_speed_px=4.0,
            road_conf=0.35, road_dir_deg=road_dir,
        )

    # 第一帧就是幽灵读数：不许照着它打满方向。
    err_first, _c = ctrl.compute_steer_signal(_frame(10.0, -48.0))
    assert abs(err_first) < 0.45, f"一帧蹦出来的偏移不该兑现成满舵，err={err_first:+.2f}"
    assert err_first <= 0.0, f"方向也不能被别的检测器翻转，err={err_first:+.2f}"

    # 偏移逐帧累积（真实的偏离）：必须完整采纳，而且不允许被 road_dir 反转。
    for off in (1.0, 2.0, 3.2, 4.5, 5.8):
        err, _c = ctrl.compute_steer_signal(_frame(off, -48.0))
    assert err < -0.55, f"真的偏了 5 条赛道宽，就必须照路线往左打回来，err={err:+.2f}"


def test_nitro_fires_on_a_clean_straight_even_when_the_minimap_route_is_locked():
    """小地图路线一锁定，`V` 漂移和 `N` 氮气就再也按不出来了。

    这两条原来都挂在 `not p.map_route_valid` 上 —— 那是"没有小地图路线、只靠视觉开"
    时代的条件。实战里路线锁定的帧占 99%（实测 447/451），于是 evolver 每一轮都在报
    "氮气资源未在长直道充分利用"，三轮日志里 `N` 的计数是 0。

    用户把 nitro 绑在 N、drift 绑在 V（`input.xml`：id=78 / id=86），空条按 N 是无操作，
    所以判据只要"直 + 居中 + 不危险"就够了。
    """
    ctrl = STKCerebellumController(DEFAULT_STK_PARAMS)
    straight = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_steer_deg=2.0, map_bend_deg=1.0, map_off_track_px=0.1,
        map_speed_px=6.0, nitro_ratio=0.06,
    )
    keys = ctrl.decide_keys(straight, tick_idx=1, now_mono=1.0, allow_letter_keys=True)
    assert "N" in keys, f"路线锁定的直道上就该放氮气，实际按键 {sorted(keys)}"

    # 弯道里不许放：既不安全，也没必要。
    bend = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_steer_deg=60.0, map_bend_deg=55.0, map_off_track_px=0.1,
        map_speed_px=6.0, nitro_ratio=0.9,
    )
    keys_bend = STKCerebellumController(DEFAULT_STK_PARAMS).decide_keys(
        bend, tick_idx=1, now_mono=1.0, allow_letter_keys=True)
    assert "N" not in keys_bend, f"弯道里不该放氮气，实际 {sorted(keys_bend)}"

    # 偏出跑道时也不放：先把车摆正。
    off = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_steer_deg=2.0, map_bend_deg=1.0, map_off_track_px=2.4,
        map_speed_px=6.0, nitro_ratio=0.9,
    )
    keys_off = STKCerebellumController(DEFAULT_STK_PARAMS).decide_keys(
        off, tick_idx=1, now_mono=1.0, allow_letter_keys=True)
    assert "N" not in keys_off, f"偏出跑道时不该放氮气，实际 {sorted(keys_off)}"


def test_the_trace_ledger_can_be_written_from_the_very_first_tick():
    """逐帧台账要读的字段，构造完就必须存在。

    第十轮给台账加 `tgt`（当帧目标速度）时，我把 `last_target_speed = 0.0` 写进了
    `reset_state()` 却没写进 `__init__()` —— 单测全绿，真跑起来第一帧就
    `AttributeError` 崩在流程最外层，连一圈都没跑成。诊断层不该有能力把整局带崩。
    """
    ctrl = STKCerebellumController(DEFAULT_STK_PARAMS)
    for name in ("road_state", "last_steer_cmd", "last_target_speed",
                 "key_deadlines", "last_action_note", "action_stats"):
        assert hasattr(ctrl, name), f"台账要读 ctrl.{name}，但构造之后它不存在"

    perc = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_steer_deg=-2.0, map_bend_deg=0.0, map_speed_px=7.0,
    )
    ctrl.decide_keys(perc, tick_idx=0, now_mono=1.0, allow_letter_keys=False)
    assert math.isfinite(float(ctrl.last_target_speed)), "跑过一帧后目标速度必须是有限值"

    ctrl.reset_state()   # 每局开局都会调
    assert ctrl.last_target_speed == 0.0


# ---------------------------------------------------------------------------
# 前瞻：小地图不是"现在往哪打"，是"前面有什么"
# ---------------------------------------------------------------------------


def _l_shaped_route() -> ProjectedLoop:
    """一条 L 形路线：先沿 +x 走 60px，然后直角拐向 +y。"""
    pts = [(float(x), 0.0) for x in range(0, 60, 2)] + [(60.0, float(y)) for y in range(0, 60, 2)]
    return ProjectedLoop(
        np.asarray(pts, dtype=np.float32),
        np.full(len(pts), 3.0, dtype=np.float32),
        np.zeros(len(pts), dtype=np.float32),
        (200, 200), 0.9,
    )


def test_corner_preview_sees_the_bend_before_the_aim_point_does():
    """离弯 20px，瞄准点还是直的，但"前方有个急弯"必须已经报出来。

    这是"到弯路没办法减速直接冲出去"的机制：方向盘用的是 6.5~10px 的瞄准点，
    等它报出 30° 时车已经站在弯口，此时再减速已经来不及。
    """
    loop = _l_shaped_route()
    # 弯在 progress=60 处（x 走到 60 就改向 +y）。取 20px 之前的一帧。
    aim = loop.turn_ahead(40.0, 9.5)
    bend_now = loop.bend_at(40.0)
    bend_ahead, bend_px = loop.peak_bend(40.0, 20.0)
    assert abs(aim) < 5.0, f"瞄准点还在直道上，不该报出弯，实际 {aim:+.1f}°"
    assert bend_ahead > bend_now * 2.0, (
        f"前方 20px 内的急弯没被看见：脚下 {bend_now:.2f} → 前方 {bend_ahead:.2f} °/px")
    assert 8.0 <= bend_px <= 24.0, f"离进弯还有约 20px，实际报 {bend_px:.1f}px"

    # 越靠近，最急处越近：这是"提前准备"能成立的前提。
    d_far = loop.peak_bend(40.0, 20.0)[1]
    d_near = loop.peak_bend(50.0, 20.0)[1]
    assert d_near < d_far, f"靠近了距离反而变长：{d_far:.1f} → {d_near:.1f}px"

    # 弯进到脚下之后，"前方比脚下急多少倍"必须掉回 1 附近 —— 否则计划永远不会释放，
    # 车会带着限速一路爬过整个弯（上一版就是这样 150 秒跑不完一圈的）。
    inside_ratio = loop.peak_bend(62.0, 20.0)[0] / max(loop.bend_at(62.0), 0.05)
    assert inside_ratio < 2.2, f"已经站在弯里，比值还不下来（{inside_ratio:.2f}），计划会卡死"


def test_preview_braking_starts_before_the_corner_arrives():
    """前方 8px 有个比脚下急 4 倍的弯：现在就得松油 + 踩刹车，而不是等转角读数涨上来。"""
    perc = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_steer_deg=8.0, map_bend_deg=6.0, map_speed_px=9.0, map_off_track_px=0.1,
        map_corner_deg=30.0, map_corner_px=8.0,
        map_bend_now=1.0, map_bend_ahead=4.6, map_bend_ratio=4.6,
        map_bend_hot=True,
    )
    ctrl = STKCerebellumController(DEFAULT_STK_PARAMS)
    keys = ctrl.decide_keys(perc, tick_idx=1, now_mono=1.0, allow_letter_keys=False)
    assert ctrl.last_target_speed <= 6.6, f"前瞻没有把速度压下来，target={ctrl.last_target_speed:.1f}"
    assert ctrl.last_target_speed >= 6.0, (
        f"压得太狠（{ctrl.last_target_speed:.1f}）—— 砍到 6 以下进弯后拉不出来")
    assert "DOWN" in keys, f"该踩刹车了，实际按键 {sorted(keys)}"

    # 只是比脚下略弯一点（1.3 倍）：不该无端刹车。
    gentle = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_steer_deg=8.0, map_bend_deg=6.0, map_speed_px=9.0, map_off_track_px=0.1,
        map_corner_deg=14.0, map_corner_px=4.0,
        map_bend_now=2.6, map_bend_ahead=3.4, map_bend_ratio=1.3,
        map_bend_hot=False,
    )
    ctrl2 = STKCerebellumController(DEFAULT_STK_PARAMS)
    keys2 = ctrl2.decide_keys(gentle, tick_idx=1, now_mono=1.0, allow_letter_keys=False)
    assert "DOWN" not in keys2, f"缓弯不该刹车，实际 {sorted(keys2)}"
    assert ctrl2.last_target_speed > 8.0, f"缓弯不该压速，target={ctrl2.last_target_speed:.1f}"


def test_the_preview_plan_survives_a_single_noisy_frame():
    """刹车计划要跨帧延续：一帧预览变缓，不能把已经开始的减速立刻丢掉。"""
    ctrl = STKCerebellumController(DEFAULT_STK_PARAMS)
    hot = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_steer_deg=2.0, map_speed_px=9.0, map_off_track_px=0.1,
        map_corner_deg=40.0, map_corner_px=6.0,
        map_bend_now=1.0, map_bend_ahead=4.5, map_bend_ratio=4.5,
        map_bend_hot=True,
    )
    for tick in range(3):
        ctrl.decide_keys(hot, tick_idx=tick, now_mono=1.0 + tick * 0.04, allow_letter_keys=False)
    assert ctrl.last_safe_speed <= 6.6

    noisy = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_steer_deg=2.0, map_speed_px=9.0, map_off_track_px=0.1,
        map_corner_deg=4.0, map_corner_px=6.0,      # 一帧噪声：弯"变缓"了
        map_bend_now=2.0, map_bend_ahead=2.0, map_bend_ratio=1.0,
        map_bend_hot=False,
    )
    ctrl.decide_keys(noisy, tick_idx=3, now_mono=1.12, allow_letter_keys=False)
    assert ctrl.last_safe_speed <= 7.0, (
        f"单帧噪声就把刹车计划清了，实际 v={ctrl.last_safe_speed:.1f}")

    # 但计划**必须**过期：连续多帧都说没弯，1.1 秒之后一定要放开，否则就是把自己锁死。
    straight = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_steer_deg=1.0, map_speed_px=9.0, map_off_track_px=0.1,
        map_corner_deg=1.0, map_corner_px=0.0,
        map_bend_now=2.6, map_bend_ahead=2.6, map_bend_ratio=1.0,
        map_bend_hot=False,
    )
    for tick in range(40):
        ctrl.decide_keys(straight, tick_idx=10 + tick, now_mono=1.2 + tick * 0.04, allow_letter_keys=False)
    assert ctrl.last_safe_speed >= 90.0, f"计划过期后还在压速：v={ctrl.last_safe_speed:.1f}"
    assert ctrl.last_target_speed > 7.0, f"直道上还压着速度：{ctrl.last_target_speed:.1f}"


def test_nitro_is_not_fired_when_a_bend_is_already_in_the_preview():
    """前方 20px 内已经有急弯，这一脚氮气就是把刹不住的惯性送进弯口。"""
    bend_ahead = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_steer_deg=2.0, map_bend_deg=2.0, map_off_track_px=0.1,
        map_speed_px=7.0, nitro_ratio=0.8,
        map_corner_deg=30.0, map_corner_px=15.0,
        map_bend_now=1.0, map_bend_ahead=4.6, map_bend_ratio=4.6,
        map_bend_hot=True,
    )
    keys = STKCerebellumController(DEFAULT_STK_PARAMS).decide_keys(
        bend_ahead, tick_idx=1, now_mono=1.0, allow_letter_keys=True)
    assert "N" not in keys, f"弯就在前面还放氮气，实际 {sorted(keys)}"

    really_straight = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_steer_deg=2.0, map_bend_deg=2.0, map_off_track_px=0.1,
        map_speed_px=7.0, nitro_ratio=0.8,
        map_corner_deg=4.0, map_corner_px=0.0,
        map_bend_now=2.6, map_bend_ahead=2.6, map_bend_ratio=1.0,
        map_bend_hot=False,
    )
    keys2 = STKCerebellumController(DEFAULT_STK_PARAMS).decide_keys(
        really_straight, tick_idx=1, now_mono=1.0, allow_letter_keys=True)
    assert "N" in keys2, f"真直道就该放，实际 {sorted(keys2)}"


def _off_road_perc(**over) -> STKPerception:
    base = dict(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_steer_deg=40.0, map_bend_deg=6.0, map_off_track_px=1.6,
        map_speed_px=5.0, map_route_offset_px=4.1, map_route_halfwidth_px=2.5,
    )
    base.update(over)
    return STKPerception(**base)


def _warm_up(ctrl: STKCerebellumController, perc: STKPerception, *, frames: int = 6, step: float = 0.14):
    """先跑几帧让方向角的低通收敛，再断言 —— 第一帧的 err 永远只有真实值的 45%。"""
    for tick in range(frames):
        keys = ctrl.decide_keys(perc, tick_idx=tick, now_mono=1.0 + tick * step,
                                allow_letter_keys=False)
    return keys


def test_the_wheel_is_held_once_the_kart_is_off_the_ribbon():
    """已经出界还按"点按"打方向，偏角 60° 要转四秒才转回来 —— 这四秒车一直磨在赛道外。

    点按（40~90ms 一下、中间松 50~70ms）是为了在路面上保持走线、压左右摆；
    已经出界的时候需要的是满舵。判据：收敛之后连续两帧都要有方向键，中间不许松手。
    """
    off = _off_road_perc(map_steer_deg=60.0, map_off_track_px=1.6)
    ctrl = STKCerebellumController(DEFAULT_STK_PARAMS)
    _warm_up(ctrl, off)
    assert abs(ctrl.last_steer_cmd) >= 0.52, f"预热后 err 才 {ctrl.last_steer_cmd:.2f}，测试前提不成立"
    a = ctrl.decide_keys(off, tick_idx=20, now_mono=2.00, allow_letter_keys=False)
    b = ctrl.decide_keys(off, tick_idx=21, now_mono=2.14, allow_letter_keys=False)
    assert "RIGHT" in a and "RIGHT" in b, (
        f"出界后方向盘该握住，实际两帧分别是 {sorted(a)} / {sorted(b)}")

    # 保持时长才是"握住 / 点按"的区别：握住一次 ~105ms，点按一次 ~50ms 就松。
    holds = []
    for tick in range(6):
        now = 2.0 + tick * 0.14
        ctrl.decide_keys(off, tick_idx=30 + tick, now_mono=now, allow_letter_keys=False)
        holds.append(ctrl.key_deadlines.get("RIGHT", now) - now)
    assert min(holds) >= 0.09, f"出界后方向盘还是点按（保持 {min(holds) * 1000:.0f}ms）"

    # 还在路上、同样偏 60°：保持点按，不许变成一路死打（那会左右画龙）。
    on_road = _off_road_perc(map_steer_deg=60.0, map_off_track_px=0.0)
    taps = STKCerebellumController(DEFAULT_STK_PARAMS)
    _warm_up(taps, on_road)
    tap_holds = []
    for tick in range(6):
        now = 2.0 + tick * 0.14
        taps.decide_keys(on_road, tick_idx=30 + tick, now_mono=now, allow_letter_keys=False)
        tap_holds.append(taps.key_deadlines.get("RIGHT", now) - now)
    assert max(tap_holds) <= 0.09, f"在路面上被改成一路死打了（保持 {max(tap_holds) * 1000:.0f}ms）"


def test_a_big_heading_error_shrinks_the_brake_margin():
    """车头已经和目标差 45° 以上，还按 +1.8 的容忍度巡航，就是"到弯口才发现刹不住"。

    日志实证：t=36~39 秒，目标 5.8、速度 7.2，因为 `7.2 < 5.8+1.8` 全程不刹车，
    结果带着 7 的速度扎进 60° 的弯，滑出赛道 4px。
    """
    misaligned = _off_road_perc(map_steer_deg=70.0, map_off_track_px=0.2, map_speed_px=6.8)
    ctrl = STKCerebellumController(DEFAULT_STK_PARAMS)
    keys = _warm_up(ctrl, misaligned, frames=8)
    assert abs(ctrl.last_steer_cmd) >= 0.60, f"预热后 err 才 {ctrl.last_steer_cmd:.2f}，测试前提不成立"
    assert "DOWN" in keys, f"偏 45° 以上还压着速度巡航，实际 {sorted(keys)}"

    # 对得正（err≈0.15）时沿用宽余量：不该因为一点点角度就刹车。
    aligned = _off_road_perc(map_steer_deg=9.0, map_off_track_px=0.2, map_speed_px=6.8)
    ctrl2 = STKCerebellumController(DEFAULT_STK_PARAMS)
    keys2 = _warm_up(ctrl2, aligned, frames=8)
    assert "DOWN" not in keys2, f"对得正的时候不该刹车，实际 {sorted(keys2)}"


# ---------------------------------------------------------------------------
# 第 15 轮：走之字（从跑道外拐回来 → 一脚油冲到对面 → 再拐回来）
#
# 三件事凑在一起：
#   ① 车身朝向的估计滞后 0.78 秒 —— 拿"0.78 秒前的车头"当基准打方向，
#      舵必然压过头，于是每过一次中线就冲到对面；
#   ② 转向没有阻尼 —— 误差在快速收敛时还在加舵；
#   ③ 状态一切回 on-road，目标速度 5.2→7.5、油门 0.82→1.0，斜着加速穿过中线。
# ---------------------------------------------------------------------------


def test_the_heading_estimate_is_not_three_quarters_of_a_second_old():
    """车身朝向的滞后必须压到 ~0.2 秒。

    旧实现"往回找第一个离当前 ≥1.65~3.2px 的点"再 EMA：4px/s 时那个点要回看 0.65 秒，
    等效滞后 0.78 秒。拿它当方向盘的基准，等于永远在纠正 0.78 秒前的车头 ——
    车从跑道外拐回来时舵会一直压着，直到车身已经转过头，于是冲过中线。
    """
    from visor.games.supertuxkart.driver import STKMinimapNavigator

    nav = STKMinimapNavigator()
    nav.reset_motion()
    rng = np.random.default_rng(1)
    dt = 0.04
    x = y = 60.0
    theta = 0.0
    now = 0.0
    errs: list[float] = []
    for i in range(420):
        now += dt
        theta += math.radians(60.0) * dt          # 每秒 60°：回线时打满舵的角速度
        x += 4.0 * math.cos(theta) * dt
        y += 4.0 * math.sin(theta) * dt
        nav._trail.append((now, x + rng.normal(0, 0.3), y + rng.normal(0, 0.3)))
        nav._update_heading(now, x, y, 4.0 * dt, teleported=False)
        if i > 100 and nav._heading is not None:
            est = math.degrees(math.atan2(nav._heading[1], nav._heading[0]))
            errs.append((est - math.degrees(theta) + 180.0) % 360.0 - 180.0)

    err = np.asarray(errs)
    lag_s = abs(float(err.mean())) / 60.0
    assert lag_s <= 0.30, (
        f"朝向估计滞后 {lag_s:.2f}s（偏差 {err.mean():+.1f}°），旧实现是 0.78s 才不合格")
    assert float(err.std()) <= 15.0, f"朝向噪声 {err.std():.1f}° 太大，方向盘会跟着抖"


def test_the_wheel_is_reversed_before_the_error_crosses_zero():
    """误差快速收敛时要**提前**反打，而不是等它自己过零。

    日志实证（r1 t=39.1~39.8）：err 从 +0.07 掉到 -0.48 只用 0.7 秒，这期间方向键
    一直没反打，车就横穿了整条赛道。阻尼项让指令在 err 还是正的、但在快速变小的
    时候就翻到反方向。
    """
    from visor.games.supertuxkart.driver import STKPerception, STKCerebellumController, DEFAULT_STK_PARAMS

    def perc(deg: float) -> STKPerception:
        return STKPerception(
            map_detected=True, map_valid=True, map_route_valid=True,
            map_steer_deg=deg, map_bend_deg=6.0, map_off_track_px=0.0,
            map_speed_px=5.0, map_route_offset_px=1.0, map_route_halfwidth_px=2.5,
        )

    ctrl = STKCerebellumController(DEFAULT_STK_PARAMS)
    reversed_early = False
    crossed = False
    seq = [60.0, 60.0, 55.0, 48.0, 40.0, 30.0, 20.0, 12.0, 5.0, 0.0, -6.0, -12.0]
    for i, deg in enumerate(seq):
        keys = ctrl.decide_keys(perc(deg), tick_idx=i, now_mono=1.0 + i * 0.04,
                                allow_letter_keys=False)
        err = ctrl.last_steer_cmd
        if err < 0.0:
            crossed = True
        if not crossed and err > 0.0 and "LEFT" in keys:
            reversed_early = True
    assert crossed, "测试前提不成立：err 一直没变号"
    assert reversed_early, "误差还在收敛就一路不加刹车式地打同一边，反打只能等它过零"


def test_the_throttle_is_not_floored_while_the_nose_is_still_off():
    """"一脚油又跑对面去了"：刚回到路面时 err 还有 0.3~0.5，这时候不许给满油。

    日志实证 t=38.9→39.8：状态一切回 on-road，目标速度 5.2→7.5、油门 0.82→1.0，
    速度 1.7→6.3，同一秒 err 从 +0.32 掉到 -0.48。
    """
    from visor.games.supertuxkart.driver import STKPerception, STKCerebellumController, DEFAULT_STK_PARAMS

    misaligned = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_steer_deg=45.0, map_bend_deg=6.0, map_off_track_px=0.2,
        map_speed_px=4.0, map_route_offset_px=1.4, map_route_halfwidth_px=2.5,
    )
    ctrl = STKCerebellumController(DEFAULT_STK_PARAMS)
    _warm_up(ctrl, misaligned, frames=8)
    assert abs(ctrl.last_steer_cmd) >= 0.30, "测试前提不成立：err 没有达到 0.30 以上"
    assert ctrl.last_target_speed <= 6.2, (
        f"车头还歪着 {ctrl.last_steer_cmd:.2f}，目标速度却是 {ctrl.last_target_speed:.1f}")

    aligned = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_steer_deg=4.0, map_bend_deg=3.0, map_off_track_px=0.0,
        map_speed_px=4.0, map_route_offset_px=0.2, map_route_halfwidth_px=2.5,
    )
    ctrl2 = STKCerebellumController(DEFAULT_STK_PARAMS)
    _warm_up(ctrl2, aligned, frames=8)
    assert ctrl2.last_target_speed >= 8.0, (
        f"对得正、路又直，就不该压着速度（实际 {ctrl2.last_target_speed:.1f}）")


def test_entry_speed_depends_on_distance_speed_and_projected_edge():
    from dataclasses import replace

    far = STKPerception(map_valid=True, map_route_valid=True, map_bend_hot=True,
                        map_speed_px=8, map_corner_px=16)
    def limit(p):
        return STKCerebellumController(DEFAULT_STK_PARAMS)._preview_plan(p, 1.0)[2]

    near = replace(far, map_corner_px=6)
    assert limit(far) > limit(near)
    assert limit(replace(far, map_speed_px=12)) < limit(far)
    assert limit(replace(near, map_predicted_edge_ratio=-1.6)) < limit(near)
    assert math.isinf(limit(replace(near, map_teleported=True)))


def test_predicts_outside_of_right_corner_before_crossing_edge():
    from visor.stk_driver import STKMinimapNavigator

    route = _l_shaped_route()
    nav = STKMinimapNavigator()
    nav._heading = (1.0, 0.0)
    nav._speed_ema = 12
    pos = (59.0, 0.0)
    info = nav._follow_projected_route(route.mask, route, pos, teleported=False, backing=False)
    assert info["map_off_track_px"] == 0
    assert info["map_predicted_edge_ratio"] < -1
    assert info["map_steer_deg"] > info["map_rejoin_deg"]
