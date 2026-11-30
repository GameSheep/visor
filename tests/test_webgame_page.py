import numpy as np

from autogame.vision.webgame_page import candidate, unchanged


def test_quest_needs_instruction_and_yields_to_dialogue():
    frame = np.zeros((600, 900, 3), np.uint8)
    quest = ("[主线]热情的书店老板", (30, 240, 190, 260))
    hint = ("找到书店老板", (30, 265, 150, 285))
    assert candidate(frame, [quest]) is None
    assert candidate(frame, [quest, hint]) == quest
    reward = ("任务奖励", (30, 310, 130, 330))
    reply = ("这种小事你竟然记得这么清楚", (30, 350, 240, 370))
    assert candidate(frame, [quest, hint, reward, reply]) is None
    frame[371:373, 30:240] = (0, 220, 255)
    assert candidate(frame, [quest, hint, reward, reply]) == reply


def test_ambiguous_choices_and_stale_frame():
    frame = np.zeros((320, 400, 3), np.uint8)
    box = (80, 100, 220, 125)
    assert candidate(frame, [("点击前往", box), ("跳过对话", (20, 30, 90, 50))]) is None
    assert candidate(frame, [("充值", box)]) is None
    assert not unchanged(frame, 255-frame, box)

def test_novel_task_labels_need_a_visible_button():
    import cv2
    from autogame.vision.webgame_page import task_buttons
    frame = np.zeros((320, 480, 3), dtype=np.uint8)
    row = ("前往山谷", (75, 100, 155, 120))
    assert not task_buttons(frame, [row])
    cv2.rectangle(frame, (60, 92), (170, 128), (220, 220, 220), 2)
    assert task_buttons(frame, [row]) == [row]
    assert not task_buttons(frame, [("前往充值", row[1])])
