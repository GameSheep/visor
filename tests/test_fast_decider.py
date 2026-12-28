"""fast_decider 的规则/兜底/解析测试（不依赖任何模型服务）。"""

import pytest

from tools.fast_decider import ACTION_IDS, FastDecider, _parse_user, choose


@pytest.fixture(scope="module")
def d() -> FastDecider:
    # 模型兜底可选依赖 scikit-learn；没装时跳过依赖它的用例，纯规则用例照常跑。
    pytest.importorskip("sklearn")
    return FastDecider()


def test_not_in_game_goes_esc(d):
    r = d.decide({"in_game": False, "gate_reason": "unmatched", "summary": "画面没认出来"})
    assert r["action"] == "esc"


def test_pickup_frame_wins(d):
    r = d.decide({"in_game": True, "aframe": True, "monsters": 3,
                  "summary": "脚下有拾取提示，旁边 3 只怪"})
    assert r["action"] == "pickup"


def test_pillar_goes_approach(d):
    r = d.decide({"in_game": True, "pillars": 2, "summary": "视野里有 2 个光柱"})
    assert r["action"] == "approach_nearest"


def test_danger_monster_goes_attack(d):
    r = d.decide({"in_game": True, "monsters": 3, "summary": "被 3 只怪围住，血在掉"})
    assert r["action"] == "attack_nearest"


def test_unknown_situation_goes_others(d):
    r = d.decide({"in_game": True, "summary": "背包满了，不知道怎么处理"})
    assert r["action"] == "others"


def test_unavailable_action_is_never_chosen(d):
    r = d.decide({"in_game": True, "pillars": 2, "summary": "视野里有 2 个光柱"},
                 available=["wait", "esc"])
    assert r["action"] in {"wait", "esc", "others"}


def test_parse_laya_payload():
    parsed = _parse_user({
        "现在的情况": {"summary": "有 2 个光柱", "掉落光柱": 2},
        "你可以做的动作（只能从这里选）": "- pickup（拾取）：x\n- approach_nearest（走）：x",
        "最近做过什么": "- 3s 做了 wait",
    })
    assert parsed["kind"] == "action"
    assert parsed["available"] == ["pickup", "approach_nearest"]
    assert parsed["situation"]["掉落光柱"] == 2


def test_non_action_payload_is_guarded():
    parsed = _parse_user({"health": {"miss_streak": 3}, "ledger": []})
    assert parsed["kind"] == "text"


def test_action_ids_match_registry():
    from visor.decision.actions import DEFAULT_ACTIONS
    assert set(ACTION_IDS) == {a.id for a in DEFAULT_ACTIONS}


# ---------------------------------------------------------------------------
# /v1/decide 契约：场景 + 自由文本候选
# ---------------------------------------------------------------------------

def test_choose_dodge_against_big_hit():
    r = choose(
        "当前生命值低于20%，Boss正在读条高伤全屏技能。",
        "当前最优操作是什么？",
        ["立即翻滚闪避", "原地硬扛贪刀", "使用大药回血"],
    )
    a = r["answers"]["action"]
    assert a["choice"] == "立即翻滚闪避"
    assert a["type"] == "choice"
    assert set(a["probabilities"]) == {"立即翻滚闪避", "原地硬扛贪刀", "使用大药回血"}
    assert 0.0 <= a["confidence"] <= 1.0


def test_choose_heal_when_no_threat():
    r = choose("血量只剩10%，附近没有怪，背包里有大药。", "该做什么？",
               ["使用大药回血", "继续打怪", "原地等待"])
    assert r["answers"]["action"]["choice"] == "使用大药回血"


def test_choose_attack_ignores_negated_cast():
    # "没有技能读条" 不能被当成 Boss 正在读条
    r = choose("Boss只剩丝血，没有技能读条，我状态很好。", "该做什么？",
               ["继续打Boss", "后撤闪避", "喝药回血"])
    assert r["answers"]["action"]["choice"] == "继续打Boss"


def test_choose_unknown_scene_has_zero_confidence():
    r = choose("今天天气不错。", "该做什么？", ["方案甲", "方案乙", "方案丙"])
    a = r["answers"]["action"]
    assert a["choice"] == "方案甲"
    assert a["confidence"] == 0.0


def test_v1_decide_http_contract():
    from fastapi.testclient import TestClient
    from tools.fast_decider import make_app

    client = TestClient(make_app(None))  # 不加载 sklearn
    r = client.post("/v1/decide", json={
        "scenario": "当前生命值低于20%，Boss正在读条高伤全屏技能。",
        "question": "当前最优操作是什么？",
        "candidates": ["立即翻滚闪避", "原地硬扛贪刀", "使用大药回血"],
    })
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "fast-decider-local"
    assert body["answers"]["action"]["choice"] == "立即翻滚闪避"
    assert body["answers"]["action"]["type"] == "choice"
    assert body["usage"]["output_tokens"] == 0
    assert "latency_ms" in body

    bad = client.post("/v1/decide", json={"scenario": "x", "candidates": []})
    assert bad.status_code == 400
