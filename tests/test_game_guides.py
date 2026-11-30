import asyncio

from autogame.config import ArbiterConfig
from autogame.decision import page_choice
from autogame.game_guides import apply_guide, guide_for, read_guides, save_guide


def test_persist_and_match_game_notes(tmp_path, monkeypatch):
    monkeypatch.setattr("autogame.game_guides.paths.data", lambda name: tmp_path/name)
    save_guide("通用", "完成主线")
    save_guide("传奇", "继续阅读")
    save_guide("原始传奇", "不要跳过对话")
    assert guide_for("原始传奇 - 游戏大厅", read_guides()) == "完成主线\n不要跳过对话"
    assert guide_for("另一款游戏", read_guides()) == "完成主线"
    save_guide("原始传奇", "")
    assert guide_for("原始传奇", read_guides()) == "完成主线\n继续阅读"


def test_player_can_name_or_forbid_visible_target():
    go = ("出发探险", (10, 20, 40, 50))
    skip = ("跳过对话", (60, 20, 80, 50))
    assert apply_guide([skip], [go, skip], "点击「出发探险」，不要点击「跳过对话」") == [go]
    assert apply_guide([], [], "点击「出发探险」") == []


def test_single_candidate_still_obeys_player_notes(monkeypatch):
    note = "只在胜利后继续"
    def choose(cfg, labels, context, guide):
        assert guide == note
        return None
    monkeypatch.setattr(page_choice, "choose_page_action", choose)
    async def run():
        selector = page_choice.PageDecision(ArbiterConfig(webgame_mode="enforce"), note)
        rows = [("继续游戏", (10,20,40,50))]
        assert selector.observe(rows, rows) is None
        await selector.task
        assert selector.observe(rows, rows) is None
    asyncio.run(run())
