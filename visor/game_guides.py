"""前台游戏的用户玩法说明，网页编辑器与 F8 使用同一份数据。"""
import json
import re

from . import paths
from .atomic import locked_update_json


def read_guides():
    path = paths.data("game-guides.json")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def save_guide(game, text):
    if not isinstance(game, str) or not isinstance(text, str):
        raise ValueError("请输入游戏名和玩法说明")
    game, text = game.strip(), text.strip()
    if not 1 <= len(game) <= 100 or len(text) > 3000:
        raise ValueError("游戏名限 1 至 100 字，玩法说明限 3000 字")

    def update(guides):
        if text:
            guides[game] = text
        else:
            guides.pop(game, None)
        return guides

    locked_update_json(paths.data("game-guides.json"), update, default={})


def guide_for(title, guides):
    matches = [key for key in guides if key != "通用" and key.casefold() in title.casefold()]
    game = max(matches, key=len, default=None)
    return "\n".join(filter(None, (guides.get("通用"), guides.get(game))))


def apply_guide(choices, rows, guide):
    """把用户点名的可见按钮加入候选，剔除明确禁止的按钮。"""
    named = set(re.findall(r"(?:点击|选择|点)\s*[「“\"]([^」”\"\n]{1,40})[」”\"]", guide))
    normalized = re.sub(r"[\s「」“”\"]", "", guide)
    result = []
    for row in [*choices, *(row for row in rows if row[0] in named)]:
        text, _ = row
        if row not in result and not any(p + text in normalized for p in
                ("不要", "禁止", "不要点", "不要点击", "禁止点击", "不要选择", "不要按")):
            result.append(row)
    return result
