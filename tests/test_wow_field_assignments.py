import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from visor.games.wow_classic.assignments import SERVICES, FieldAssignments
from visor.games.wow_classic.field_session import FieldSession
from visor.games.wow_classic.order_book import OrderBook
from visor.games.wow_classic.state import WorldSnapshot
from visor.games.wow_classic.tracker import tracker_entries


def world():
    s = WorldSnapshot(now=10)
    s.ui.screen_mode = "world"
    s.ui.hud_visible = True
    s.self_state.in_combat = False
    return s


def cues(*names):
    return {name: (40 + i, 80 + i) for i, name in enumerate(names)}


@pytest.mark.parametrize("kind", SERVICES)
def test_service_needs_ack_then_new_receipt(kind):
    order = {
        "kind": kind,
        "id": "visit",
        "item": "Ore",
        "amount": 35,
        "max_total": 60,
        "min_total": 35,
        "recipient": "Alt",
    }
    plan = FieldAssignments([order])
    panel, _, _, button = SERVICES[kind]
    hits = cues(
        "panel:" + panel,
        "selected:Ore",
        "failed:Ore",
        "attached:Ore",
        "money_empty",
        "attachment_empty",
        "free_mail",
        button,
        "confirm_buyout",
    )
    rows = {"balance": "100", "total": "35", "recipient": "Alt"}
    s = world()
    act = plan.step(s, hits, rows, None)
    assert act.command and act.receipt == "done:visit"
    assert plan.pending is None
    plan.sent(act, s.now)
    assert not plan.step(s, hits, rows, None).command
    hits.update(cues("done:visit"))
    plan.step(s, hits, rows, None)
    assert plan.step(s, hits, rows, None).terminal


def test_order_reloads_future_steps_and_recovers_unacknowledged_transaction(tmp_path):
    o = {"kind": "bank_deposit", "id": "store", "item": "Ore"}
    path = tmp_path / "plan.json"
    path.write_text(json.dumps([o]))
    book = OrderBook(path, tmp_path, [], False)
    book.prepare(o, "done:store")
    new = OrderBook(path, tmp_path, [], False)
    assert new.active.pending == "done:store"
    path.write_text(json.dumps([dict(o, item="Herb")]))
    new.stamp = None
    with pytest.raises(ValueError):
        new.reload(3)
    new.complete(o)
    path.write_text(json.dumps([o, dict(o, id="herb", item="Herb")]))
    new.reload(6)
    assert new.active.orders == [dict(o, id="herb", item="Herb")]


def test_protection_budgets_and_row_selection():
    s = world()
    o = {
        "kind": "auction_buy",
        "id": "purchase",
        "item": "Ore",
        "max_total": 50,
        "reserve": 20,
    }
    plan = FieldAssignments([o])
    hits = cues("panel:browse", "listing:a", "listing:b", "confirm_buyout")
    rows = {
        "listing_name:a": "Ore",
        "listing_name:b": "Ore",
        "listing_total:a": "12",
        "listing_total:b": "10",
    }
    assert plan.step(s, hits, rows, None).command.x == hits["listing:b"][0]
    hits.update(cues("selected:Ore"))
    for total, balance in (("11?", "100"), ("51", "100"), ("30", "49")):
        assert not plan.step(
            s, hits, {"total": total, "balance": balance}, None
        ).command
    plan = FieldAssignments(
        [{"kind": "mail_item", "id": "send", "item": "Ore", "recipient": "Alt"}],
        ["Ore"],
    )
    assert not plan.step(
        s, cues("panel:compose", "send", "attached:Ore"), {"recipient": "Alt"}, None
    ).command


def test_party_entry_requires_group_portal_load_and_inside_marker():
    p = FieldAssignments([{"kind": "instance", "id": "mine", "leader": "Tank"}])
    s = world()
    h = cues("party:Tank", "at:mine", "group_ready", "portal_centered")
    a = p.step(s, h, {}, None)
    assert a.command.key == "W"
    p.sent(a, s.now)
    assert not p.step(s, cues("inside:mine"), {}, None).terminal
    s.ui.screen_mode = "loading"
    assert not p.step(s, {}, {}, None).command
    s.ui.screen_mode = "world"
    p.step(s, cues("inside:mine"), {}, None)
    assert p.step(s, {}, {}, None).terminal


def test_session_reload_reconnect_limits_and_accounting(tmp_path):
    sess = FieldSession(
        tmp_path, {"reconnect": True, "telemetry": True, "snapshot_s": 3}, 0
    )
    s = world()
    s.ui.screen_mode = "disconnected"
    for t in (1, 12, 23):
        s.now = t
        a = sess.decide(s, cues("reconnect"))
        assert a.command
        sess.sent(a, t)
    assert not sess.decide(s, cues("reconnect")).command
    frame = np.zeros((32, 32, 3), np.uint8)
    for t, balance in ((1, 50), (5, 65), (9, 60)):
        s.now, s.quest_bag.gold_copper = t, balance
        sess.observe(s, "rest", frame, False)
    data = json.loads((tmp_path / "status.json").read_text())
    assert (data["income"], data["expenses"]) == (15, 5)
    assert len(list((tmp_path / "screenshots").glob("*.jpg"))) == 3
    (tmp_path / "session.json").write_text('{"max_online_s":5}')
    s.ui.screen_mode = "world"
    s.now = 30
    assert sess.decide(s, cues("logout_button")).command
    assert sess.decide(s, cues("character_select")).terminal


def test_periodic_quest_markers_preserve_title():
    rows = {"title:0": "[Weekly] Fish", "objective:0:0": "Gather Fish 0/4"}
    q = tracker_entries(rows)[0]
    assert q.recurrence == "weekly" and q.title == rows["title:0"]


def test_runner_checks_fresh_recipient_and_persists_intent_before_hid(
    tmp_path, monkeypatch
):
    import cv2

    from visor.games.wow_classic import screen_runner as runner

    # Every cue is a different calibrated patch. Only one tiny OCR rectangle
    # changes between the planned send and the second capture before dispatch.
    frame = np.full((450, 800, 3), (45, 105, 48), np.uint8)
    rng = np.random.default_rng(13)
    templates = {}
    patches = {}
    for i, name in enumerate(
        ("hud", "panel:compose", "selected:Alt", "send", "attachment_empty", "done:pay")
    ):
        x, y = 40 + i * 43, 25
        patch = rng.integers(0, 255, (16, 16, 3), dtype=np.uint8)
        filename = f"{i}.png"
        cv2.imwrite(str(tmp_path / filename), patch)
        templates[name] = {"region": [x, y, 16, 16], "file": filename}
        patches[name] = (x, y, patch)
        if name != "done:pay":
            frame[y : y + 16, x : x + 16] = patch
    regions = {
        f"order:{k}": [10 + i * 8, 95, 4, 4]
        for i, k in enumerate(("recipient", "total", "balance"))
    }
    (tmp_path / "profile.json").write_text(
        json.dumps({"size": [800, 450], "regions": regions, "templates": templates})
    )
    orders = tmp_path / "queue.json"
    orders.write_text(
        json.dumps(
            [
                {
                    "kind": "mail_gold",
                    "id": "pay",
                    "item": "Alt",
                    "recipient": "Alt",
                    "amount": 40,
                }
            ]
        )
    )
    reads = []

    class OCR:
        def __init__(self, *_):
            pass

        def read_text(self, image, x, y, w, h):
            if x == 10:
                name = "Other" if image[y, x, 0] == 200 else "Alt"
                reads.append(name)
                return name
            return {18: "40", 26: "100"}[x]

    monkeypatch.setattr(runner, "TesseractOCR", OCR)
    requests = []
    commands = []

    def grab():
        img = frame.copy()
        if len(requests) == 1:
            img[95:99, 10:14] = 200
        if commands:
            x, y, patch = patches["done:pay"]
            img[y : y + 16, x : x + 16] = patch
        requests.append(1)
        return img

    def emit(cmd):
        states = list(tmp_path.glob("orders-*.json"))
        assert (
            len(states) == 1
            and json.loads(states[0].read_text())["intent"]["receipt"] == "done:pay"
        )
        commands.append(cmd)

    backend = runner._RuntimeBackend(grab, emit, lambda: len(requests) < 12, 800, 450)
    monkeypatch.setattr(runner, "_open_backend", lambda args, stack: backend)
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    args = SimpleNamespace(profile=tmp_path, orders=orders)
    runner.run(args)
    assert reads[:4] == ["Alt", "Other", "Alt", "Alt"]
    assert len(commands) == 1 and commands[0].x == patches["send"][0] + 8
    state = json.loads(next(tmp_path.glob("orders-*.json")).read_text())
    assert state["completed"] == ["pay"] and state["intent"] is None
    requests.clear()
    runner.run(args)
    assert len(commands) == 1


def test_session_combat_and_emergency_priorities(tmp_path):
    sess = FieldSession(tmp_path, {"boss_phases": ["nova"], "gm_logout": True}, 0)
    s = world()
    s.self_state.in_combat = True
    s.self_state.hp_pct = 70
    assert sess.decide(s, cues("phase:nova", "response:nova")).command
    assert sess.decide(s, cues("multiple_engaged", "aoe_ready", "cc_active")) is None
    assert sess.decide(s, cues("threat_high", "party_non_tank")).command is None
    assert sess.decide(s, cues("dispellable", "dispel_ready")).command
    s.self_state.hp_pct = 18
    assert sess.decide(s, cues("phase:nova", "response:nova")) is None
    s.self_state.in_combat = False
    assert sess.decide(s, cues("enemy_guard", "escape:left")).command.key == "Q"
    assert sess.decide(s, cues("gm_notice", "logout_button")).command


def test_gather_route_remembers_depletion_and_waits_for_clear_path():
    from visor.games.wow_classic.state import NearbyUnit

    plan = FieldAssignments(
        [
            {
                "kind": "gather_route",
                "id": "herbs",
                "nodes": ["ford", "farm"],
                "respawn_s": 30,
            }
        ]
    )
    s = world()
    s.surroundings.nearby_units = [NearbyUnit("wolf", "patrol", (300, 150))]
    assert not plan.step(s, cues("node:ford"), {}, None).command
    s.surroundings.nearby_units = []
    assert (
        plan.step(s, cues("harvested:ford", "node:farm"), {}, None).label
        == "gather:farm"
    )
    s.now += 31
    assert plan.step(s, cues("node:ford"), {}, None).label == "gather:ford"


def test_craft_batch_checks_materials_and_count():
    plan = FieldAssignments(
        [
            {
                "kind": "craft",
                "id": "fish",
                "item": "Fish steak",
                "quantity": 3,
                "ingredients": {"fish": 2},
            }
        ]
    )
    s = world()
    hits = cues("panel:craft", "selected:Fish steak", "create_batch")
    s.quest_bag.items["fish"] = 5
    assert not plan.step(s, hits, {"quantity": "3"}, None).command
    s.quest_bag.items["fish"] = 6
    assert not plan.step(s, hits, {"quantity": "2"}, None).command
    assert plan.step(s, hits, {"quantity": "3"}, None).receipt == "done:fish"


@pytest.mark.parametrize(
    "screen_label,expected_hud", [("Westfall-1.jpg", False), ("Westfall-3.jpg", True)]
)
def test_archive_world_photos_never_submit_market_order(screen_label, expected_hud):
    import cv2

    from visor.games.wow_classic.perception import ScreenPerceptionExtractor
    from visor.games.wow_classic.pixels import ScreenProfile

    base = Path(__file__).resolve().parents[1] / ".scratch"
    fn = base / "wow-vanilla-outdoors-1204" / screen_label
    if not fn.exists():
        pytest.skip("缺少原版野外截图")
    profile = ScreenProfile(base / "wow-archive-audit/profile-E2")
    snap, _, hits = ScreenPerceptionExtractor(profile).extract(
        cv2.imread(str(fn)), now=10
    )
    assert snap.ui.hud_visible == expected_hud
    plan = FieldAssignments(
        [{"kind": "auction_buy", "id": "ore", "item": "Tin", "max_total": 100}]
    )
    a = plan.step(snap, hits, {}, None)
    assert a is None or a.command is None


def test_fish_cooking_visits_water_then_camp_and_counts_product():
    p = FieldAssignments(
        [
            {
                "kind": "fish_cook",
                "id": "food",
                "fish": "raw",
                "water": "lake",
                "camp": "fire",
                "recipe": "Fish",
                "output": "meal",
                "quantity": 2,
            }
        ]
    )
    s = world()
    s.quest_bag.items = {"raw": 0, "meal": 0}
    prof = SimpleNamespace(
        step_fishing=lambda *_: SimpleNamespace(
            label="cast", command=SimpleNamespace(key="1")
        )
    )
    assert p.step(s, cues("at:lake"), {}, None, prof).label == "cast"
    s.quest_bag.items["raw"] = 2
    nav = SimpleNamespace(travel=lambda dest, *_: (dest, None))
    assert p.step(s, cues("at:lake"), {}, nav, prof).label == "fire"
    a = p.step(s, cues("at:fire", "selected:Fish", "create"), {}, nav, prof)
    assert a.command and a.label == "cook:0"
    s.quest_bag.items.update(raw=0, meal=2)
    p.step(s, cues("at:fire"), {}, nav, prof)
    assert p.step(s, {}, {}, nav, prof).terminal


def test_currency_fields_verified_against_current_pixels():
    import numpy as np

    from visor.games.wow_classic.assignments import OrderReader

    image = np.zeros((12, 30, 3), np.uint8)
    values = iter(("1", "25", "07", "2", "00", "15"))
    reader = OrderReader(
        {
            f"order:total.{k}": (i * 8, 0, 6, 6)
            for i, k in enumerate(("gold", "silver", "copper"))
        },
        SimpleNamespace(read_text=lambda *_: next(values)),
    )
    assert reader.read(image)["total"] == "12507"
    assert reader.read(image)["total"] == "12507"
    assert reader.read(image, verify=True)["total"] == "20015"


def test_predicted_crossing_blocks_edge_only_while_patrol_is_approaching():
    from visor.games.wow_classic.operations import FieldOperations
    from visor.games.wow_classic.state import NearbyUnit

    s = world()
    s.ui.screen_w, s.ui.screen_h = 800, 600
    s.surroundings.nearby_units = [
        NearbyUnit("wolf", "enemy", (500, 300), approaching=True, vel_xy=(-120, 0))
    ]
    assert FieldOperations.dangerous_hops(s, {"toward:gate": (400, 180)}) == {"gate"}
    s.surroundings.nearby_units[0].approaching = False
    assert not FieldOperations.dangerous_hops(s, {"toward:gate": (400, 180)})


def test_auction_listing_amount_incremental_keys_and_boundaries():
    o = {
        "kind": "auction_sell",
        "id": "sell",
        "item": "Ore",
        "min_total": 90,
        "max_total": 200,
        "price_samples": [91, 120, 500],
    }
    plan = FieldAssignments([o])
    s = world()
    h = cues(
        "panel:auctions",
        "selected:Ore",
        "focus:copper",
        "input:copper",
        "create_auction",
    )
    rows = {"total": "100", "gold": "0", "silver": "1", "copper": "0"}
    assert plan.step(s, h, rows, None).command.key == "BACKSPACE"
    h.update(cues("empty:copper"))
    rows["copper"] = ""
    assert plan.step(s, h, rows, None).command.key == "1"
    rows["copper"] = "1"
    assert plan.step(s, h, rows, None).command.key == "9"
    rows.update(copper="19", total="119")
    assert plan.step(s, h, rows, None).receipt == "done:sell"


def test_client_supervisor_restarts_only_abnormal_exits(tmp_path, monkeypatch):
    from visor.games.wow_classic import screen_runner as runner

    exe = tmp_path / "WoW.exe"
    exe.touch()
    codes = iter([7, 0])
    launches = []

    def launch(command, cwd):
        assert command == [str(exe)] and cwd == tmp_path
        code = next(codes)
        launches.append(code)
        return SimpleNamespace(poll=lambda: code)

    monkeypatch.setattr(runner.subprocess, "Popen", launch)
    monkeypatch.setattr(runner, "run", lambda _: None)
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    assert runner.main(["--client-exe", str(exe)]) == 0
    assert launches == [7, 0]


def test_session_whisper_one_reply_per_notice_and_rest_timing(tmp_path):
    s = world()
    s.self_state.posture = "standing"
    controls = FieldSession(
        tmp_path, {"whisper_reply": True, "work_s": 10, "rest_s": 4}, 0
    )
    s.now = 1
    h = cues("whisper", "reply_macro")
    a = controls.decide(s, h)
    assert a.label == "reply_macro"
    controls.sent(a, s.now)
    assert controls.decide(s, h) is None
    controls.decide(s, {})
    assert controls.decide(s, h).command
    s.now = 11
    sit = controls.decide(s, cues("safe_camp"))
    assert sit.command.key == "X"
    controls.sent(sit, s.now)
    assert controls.decide(s, cues("safe_camp")).command is None
    s.now = 16
    assert controls.decide(s, {}) is None


def test_invalid_live_edit_pauses_orders_until_repaired(tmp_path):
    source = tmp_path / "work.json"
    source.write_text('[{"kind":"follow","id":"meet","leader":"Tan"}]')
    book = OrderBook(source, tmp_path, (), False)
    source.write_text("[")
    assert book.refresh(3)
    assert book.refresh(4)
    source.write_text('[{"kind":"follow","id":"meet","leader":"Tek"}]')
    assert not book.refresh(6)
    assert book.active.orders[0]["leader"] == "Tek"


def test_portable_auction_price_formats():
    from visor.games.wow_classic.assignments import money_in_copper

    assert [
        money_in_copper(t)
        for t in ["22¢", "23c", "2s 99c", "1金3银1铜", "2c other", "-9"]
    ] == [22, 23, 299, 10301, None, None]


def test_real_aux_listing_rows_with_tesseract():
    import hashlib

    import cv2

    from visor.games.wow_classic.assignments import OrderReader
    from visor.vision.ocr import TesseractOCR

    fn = Path(__file__).resolve().parents[1] / ".scratch/wow-aux-112/hI6ODqM.png"
    if not fn.exists():
        pytest.skip("未缓存 aux 1.12 作者发布的拍卖搜索结果截图")
    assert (
        hashlib.sha256(fn.read_bytes()).hexdigest()
        == "d6430b71e617220823565a9b13d16ce8d01948ecdb45288349760b0894676d16"
    )
    pytest.importorskip("pytesseract")
    try:
        ocr = TesseractOCR("eng")
    except RuntimeError:
        pytest.skip("未安装可执行的 Tesseract")
    image = cv2.imread(str(fn))
    regions = {}
    hits = cues("panel:browse", "panel_guard:browse")
    for row in (2, 3, 4, 5):
        y = 139 + round(22.8 * row)
        regions[f"order:listing_name:{row}"] = (40 if row == 2 else 52, y, 235, 21)
        regions[f"order:listing_total:{row}"] = (841, y, 58, 21)
        hits["listing:" + str(row)] = (28, y + 10)
    rows = OrderReader(regions, ocr).read(image)
    plan = FieldAssignments(
        [
            {
                "kind": "auction_buy",
                "id": "sample",
                "item": "Boar Intestines",
                "max_total": 25,
            }
        ]
    )
    snap = world()
    snap.ui.screen_mode, snap.ui.hud_visible, snap.self_state.in_combat = (
        "service_panel",
        False,
        None,
    )
    assert all(
        rows["listing_name:" + str(i)] == "Boar Intestines" for i in (2, 3, 4, 5)
    )
    from visor.games.wow_classic.assignments import money_in_copper

    assert [money_in_copper(rows["listing_total:" + str(i)]) for i in (2, 3, 4, 5)] == [
        22,
        23,
        24,
        32,
    ]
    action = plan.step(snap, hits, rows, None)
    assert action.label == "listing:2" and action.receipt is None
    assert (action.command.x, action.command.y) == hits["listing:2"]
