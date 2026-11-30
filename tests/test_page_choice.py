import asyncio

from autogame.config import ArbiterConfig
from autogame.decision import page_choice as pc
from autogame.vision.webgame_page import prompt_key


def test_keyboard_prompts_require_explicit_instruction():
    assert prompt_key("按下【空格键】继续") == "SPACE"
    assert prompt_key("按ENTER开始") == "ENTER"
    assert prompt_key("充值后按回车继续") is None


def test_choices_are_revalidated_and_shadow_is_respected(monkeypatch):
    monkeypatch.setattr(pc, "choose_page_action", lambda cfg, labels, context, guide: labels[0])
    async def run(mode):
        rows = [("下一步", (10, 30, 40, 50)), ("继续游戏", (60, 30, 100, 50))]
        selector = pc.PageDecision(ArbiterConfig(mode="shadow", webgame_mode=mode))
        assert selector.observe(rows, []) is None
        await selector.task
        assert selector.observe(rows, []) == (rows[0] if mode=="enforce" else None)
        assert selector.observe([], []) is None
        assert selector.observe(rows, []) is None
        await selector.task
        moved = [(rows[0][0], (200, 60, 260, 90)), rows[1]]
        assert selector.observe(moved, []) is None
        await selector.task
    asyncio.run(run("enforce"))
    asyncio.run(run("shadow"))


def test_page_experience_reduces_model_calls_and_summarizes(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(pc, "choose_page_action",
                        lambda cfg, labels, context, guide: calls.append(labels) or labels[0])

    exp_path = tmp_path / "experiences.json"
    exp = pc.PageExperience(exp_path, verify_hits=2, summary_every=5)
    rows = [("出发探险", (10, 30, 80, 60)), ("跳过", (100, 30, 160, 60))]

    async def run():
        # 前两次由模型选择，并确认画面推进
        for _ in range(2):
            sel = pc.PageDecision(ArbiterConfig(mode="enforce", webgame_mode="enforce"), experience=exp)
            assert sel.observe(rows, []) is None
            await sel.task
            assert sel.observe(rows, []) == rows[0]
            sel.confirm_progress(succeeded=True)
        assert len(calls) == 2

        # 晋升为已验证经验后，直接本地命中，不再调用模型
        sel2 = pc.PageDecision(ArbiterConfig(mode="enforce", webgame_mode="enforce"), experience=exp)
        assert sel2.observe(rows, []) == rows[0]
        assert sel2.task is None
        assert len(calls) == 2

    asyncio.run(run())
    summary = exp.summarize()
    assert summary["verified_entries"] == 1
    assert summary["l0_hits"] == 1
    assert exp_path.exists()

    # 重新加载磁盘经验库仍可直接命中
    reloaded = pc.PageExperience(exp_path, verify_hits=2)
    assert reloaded.lookup("", (), ("出发探险", "跳过")) == "出发探险"
