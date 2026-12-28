from dataclasses import replace

from tests.test_wow_clean_bot import _draw_minimap_arrow, _draw_golden_bang
from tests.test_wow_leveler import _make_v2_frame
from visor.games.wow_classic.clean_bot import CleanBot
from visor.games.wow_classic.lamp_state import CommandCell, decode_lamp_frame
from visor.games.wow_classic.nav_graph import NavGraph


def scenario():
    frame = _make_v2_frame(x=31.06, y=67.13, level=4, xp=80, quests=3, quest_complete=True,
                           target_attackable=True, target_hp=100, target_level=1,
                           in_melee=True, in_follow=True, target_suitable=True)
    _draw_minimap_arrow(frame, 137)
    snap = replace(decode_lamp_frame(frame), mission_code=11, quest_strip_present=True,
                   quest_remaining=4, quest_key=69, quest_kill_pending=True, turnin_code=0)
    bot = CleanBot(NavGraph(), mode="quest", vision_first=True, target_level=10)
    bot.setup_done = True
    return bot, snap, frame


def test_pending_delivery_owns_route_until_completion_clears():
    bot, snap, frame = scenario()
    bot._start_tab_scan(0, "旧目标")
    bot.retarget_pending = True
    for t in (1, 2, 3):
        result = bot.step(snap, frame, t)
        assert bot.last_diag["plan"]["phase"] == "turnin"
        assert bot.quest_route[-1].tag == "npc_sarvis"
        assert not bot.tab_scan_active and not bot.retarget_pending
        assert result.state not in ("ENGAGE", "SCAN")
        assert not any(c.op == "mouse_click" for c in result.commands)
    assert bot._mission_anchor_fallback(snap, 4) is None
    clear = replace(snap, any_quest_complete=False, quest_count=2)
    bot.step(clear, frame, 4)
    assert bot.quest_phase == "turnin"
    bot.step(clear, frame, 5)
    assert bot.quest_phase == "kill" and not bot.quest_route
    bot.committed_until = 100
    assert bot.step(clear, frame, 7).state == "SCAN"
    assert bot.step(replace(clear, level=10), frame, 51).done


def test_known_receiver_marker_click_wait_and_defense():
    bot, snap, frame = scenario()
    snap = replace(snap, turnin_code=4, target_attackable=False)
    bot.step(snap, frame, 1)
    assert bot.quest_route[-1].tag == "npc_saltain"
    _draw_golden_bang(frame, 640, 320, height=36)
    # A distant gold object must not interrupt travel. Verify the same icon on arrival.
    assert bot.step(snap, frame, 2).state != "QUEST_NPC"
    snap = replace(snap, x=31.70, y=65.65)
    assert bot.step(snap, frame, 3).state == "QUEST_NPC"
    result = bot.step(replace(snap, hover_friendly=True, hover_npc=2), frame, 4)
    assert any(c.op == "mouse_click" and c.button == "right" for c in result.commands)
    assert not bot.step(snap, frame, 5).commands
    assert bot.step(replace(snap, combat=True, target_attackable=True), frame, 6).state == "COMBAT"
    assert bot.quest_phase == "turnin"


def test_approach_feedback_does_not_spam_strike_or_overshoot():
    bot, snap, frame = scenario()
    snap = replace(snap, any_quest_complete=False, target_is_quest=True, target_in_melee=False)
    def strikes(result):
        return [c for c in result.commands if c.op == "mouse_click" and
                (c.x, c.y) == snap.cell(CommandCell.STRIKE)]
    assert strikes(bot.step(snap, frame, 1))
    assert not bot.step(replace(snap, err_range=True), frame, 1.6).commands
    assert not bot.step(snap, frame, 2).commands
    melee = replace(snap, target_in_melee=True)
    assert not strikes(bot.step(melee, frame, 2.2))
    assert not bot.w_held
    assert strikes(bot.step(melee, frame, 2.7))
    assert not bot.step(melee, frame, 3.3).commands
    assert not strikes(bot.step(replace(melee, err_facing=True), frame, 4))


def test_tab_never_commits_a_previous_target():
    bot, snap, frame = scenario()
    snap = replace(snap, any_quest_complete=False, quest_count=0, quest_strip_present=False,
                   quest_kill_pending=False, mission_code=0)
    bot._update_quest_plan(snap, 1)
    bot._start_tab_scan(1, "test")
    bot._tab_scan_tick(snap, 1, 1280, 960)
    bot._tab_scan_tick(snap, 1.3, 1280, 960)
    bot._tab_scan_tick(snap, 1.6, 1280, 960)
    result = bot._tab_scan_tick(replace(snap, target_attackable=False), 2, 1280, 960)
    assert result.state == "SCAN" and not bot.committed_until


def test_pickup_route_and_progress_are_visible_in_console():
    from scripts.wow_bot import _format_status_line
    bot, snap, frame = scenario()
    empty = replace(snap, any_quest_complete=False, quest_count=0, quest_key=0,
                    quest_remaining=0, quest_kill_pending=False, mission_code=0)
    result = bot.step(empty, frame, 1)
    assert bot.quest_phase == "pickup"
    assert "目标Lv10 → 接任务" in _format_status_line(result, empty.to_summary(), bot)
    opened = replace(snap, any_quest_complete=False, target_attackable=False)
    result = bot.step(opened, frame, 2)
    assert bot.quest_phase == "kill" and not bot.quest_route
    assert "击杀任务 剩余4" in _format_status_line(result, opened.to_summary(), bot)


def test_unknown_receiver_searches_next_hub_after_six_views():
    bot, snap, frame = scenario()
    snap = replace(snap, x=30.84, y=66.2)
    for t in range(1, 7):
        assert bot.step(snap, frame, t).state == "QUEST_SCAN"
    assert bot.step(snap, frame, 7).state == "QUEST_WAIT"
    bot.step(snap, frame, 8)
    assert bot.quest_route[-1].tag == "npc_saltain"


def test_route_timeout_changes_approach_only_and_never_probes_distant_lamps():
    bot, snap, frame = scenario()
    _draw_golden_bang(frame, 640, 320, height=36)
    bot.step(snap, frame, 1)
    route = list(bot.quest_route)
    for t in (14, 28, 93, 185):
        result = bot.step(snap, frame, t)
        assert bot.quest_route == route and bot.quest_search_index == 0
        if t <= 28:
            assert result.state == "QUEST_REROUTE"
            assert bot.quest_travel.bypass[0].tag == "local"
        else:
            if t == 93:
                assert result.state == "RECOVERY_PROBE"
                assert len(result.commands) == 1 and result.commands[0].key in ("LEFT", "RIGHT")
            else:
                assert result.state == "QUEST_WAIT" and not result.commands
            assert not bot.quest_travel.bypass and not bot.w_held
            assert bot.last_diag["effects"]["reroute"]["blocked"]
        assert not any(c.op.startswith("mouse") for c in result.commands)
    assert bot.quest_travel.attempts == 2
    assert bot.last_diag["plan"]["stalled_s"] == 184
    assert bot.step(replace(snap, has_coords=False), frame, 186).state == "QUEST_WAIT"
    assert bot.quest_route == route


def test_progress_restarts_watchdog_and_turn_has_feedback_window():
    bot, snap, frame = scenario()
    first = bot.step(snap, frame, 1)
    assert any(c.key in ("LEFT", "RIGHT") for c in first.commands)
    assert not bot.step(snap, frame, 1.4).commands
    for t, x, y in [(10, 31.16, 67.13), (19, 31.26, 67.03), (28, 31.36, 66.81)]:
        bot.step(replace(snap, x=x, y=y), frame, t)
        assert bot.quest_travel.attempts == 0
        assert bot.quest_travel.progress_at == t
        assert not bot.quest_travel.bypass


def test_stalled_vision_advice_is_temporary_and_cannot_change_npc():
    import time
    from visor.games.wow_classic.experience_coach import WoWLLMCoach

    for kind, source, reply_at in [("avoid_terrain", "vision", 15),
                                   ("mob_camp", "local", 15),
                                   ("avoid_terrain", "local", 24)]:
        calls = []

        def scout(ctx, frame):
            calls.append(ctx)
            return dict(found=True, kind=kind, rel_deg=55, dist_yd=17, description="test")

        bot, snap, frame = scenario()
        bot.coach = WoWLLMCoach(api_key="", base_url="", scout_fn=scout, backlog_path=None)
        bot.step(snap, frame, 1)
        route = list(bot.quest_route)
        assert not calls
        # Non-blocking async dispatch: bot keeps moving with a provisional local detour while VLM thinks!
        step_stall = bot.step(snap, frame, 14)
        assert step_stall.state == "QUEST_REROUTE"
        deadline = time.monotonic() + 2
        while bot.coach.is_scout_busy() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(calls) == 1 and "npc_sarvis" in calls[0]["obstacle_note"]
        bot.step(snap, frame, reply_at)
        if source == "vision":
            assert bot.vlm_directive is not None and bot.quest_travel.bypass[0].tag == "vision"
            exp = bot.vlm_directive.expires_at
            bot.step(snap, frame, exp + 0.1)
            assert bot.vlm_directive is None
        else:
            assert bot.vlm_directive is None
            assert not bot.quest_travel.bypass or bot.quest_travel.bypass[0].tag == "local"
        assert bot.quest_route == route

def test_south_fence_crossing_resumes_chapel_route_before_search():
    bot, snap, frame = scenario()
    from visor.games.wow_classic.clean_bot import CHAPEL_ENTRY
    points = [(30.96, 67.13), (31.16, 67.13), (31.36, 66.81),
              (31.50, 66.47), CHAPEL_ENTRY.approach(), (31.50, 66.23), (31.28, 66.21), (30.84, 66.20)]
    for i, (x, y) in enumerate(points):
        result = bot.step(replace(snap, x=x, y=y), frame, 1 + 2*i)
        assert bot.quest_route[-1].tag == "npc_sarvis"
        if i < len(points) - 1:
            assert result.state != "QUEST_SCAN"
            assert (bot.quest_route[0].x, bot.quest_route[0].y) == points[i+1]
        else:
            assert result.state == "QUEST_SCAN"
