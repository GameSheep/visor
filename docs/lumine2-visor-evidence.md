# Visor 本机性能与历史证据

[返回对照分析](lumine2-visor-analysis.md) · [架构评审](lumine2-visor-design.md)

2026-12-27。代码基线为 `0924077` 加上本轮开始前的工作区修改。以下三种数字分别表示本机实验、存量记录、旧版运行复盘，不能合并成同一张成绩单。

## 一、本机 CPU 微基准

**问题**　如果在一帧内顺序运行六个现有算子，延迟主要花在哪里？增加 OpenCV 线程能否降低尾部延迟？

本机 Windows，i5-13500H，12 个物理核心，32 GB，系统列出 Iris Xe 与虚拟显示适配器。Python 3.12.10、OpenCV 5.0.0、NumPy 2.5.3。使用 CPU 上的 NumPy 数组，未启动游戏、采集、模型、执行器。OpenCV 初始线程设置为 16，实验只在临时 Python 进程中调整。

四个 1280×960 合成场景循环出现，分别是通路、死路、左堵和右堵。上方 180 行覆盖为测试用 V2 灯条画面并画入箭头，逐帧验证可解码。未绘制真实敌人和拾取窗口，因此有些算子测到的是无目标路径。第一轮每组先热身 20 次再测 200 次，用单调高精度计时器统计墙钟毫秒。

| OpenCV 线程设置 | 六项合计 P50 | P95 | P99 |
|---:|---:|---:|---:|
| 16 | 30.25 | 35.56 | 43.30 |
| 1 | 27.65 | 33.14 | 37.31 |
| 2 | 27.66 | 32.70 | 35.19 |
| 4 | 28.56 | 66.42 | 71.78 |

| 单项，毫秒 | 16 线程 P50 | 16 线程 P95 | 2 线程 P50 | 2 线程 P95 |
|---|---:|---:|---:|---:|
| V2 灯条解码，robust | 12.90 | 15.55 | 12.26 | 15.53 |
| 小地图朝向 | 0.95 | 1.51 | 0.52 | 1.18 |
| 敌方姓名板 | 8.49 | 12.31 | 7.62 | 9.69 |
| 前方通道 | 2.70 | 3.93 | 2.19 | 3.59 |
| 门洞 | 1.41 | 2.39 | 1.09 | 2.33 |
| 拾取窗口 | 3.13 | 4.57 | 3.21 | 4.89 |

合计直接由同一轮开始和结束时间计算。单项分位数相加不等于总耗时的同一分位数。

**复核顺序效应**　另起进程按 16、2、1、4、4、1、2、16 的顺序运行，每组热身 8 次，测量 64 次。两次测量的合计 P95 分别为 16 线程 43.56 / 37.56 ms，2 线程 34.70 / 33.49 ms，1 线程 33.77 / 31.56 ms，4 线程 34.73 / 35.90 ms。首轮 4 线程的高尾延迟未稳定复现，不能归因于线程数。1～2 线程值得进入实机对照，尚不建议改默认值。

**不能据此推导的结果**　这不是完整帧延迟、CPU 占用、真实识别准确率或游戏帧率。真实 PC 路径已有灯条网格缓存和解码回退，另有 V3 紧凑灯条及条件调用。上述实验逐帧强制调用六项，使用 V2 且未传入缓存。也没有运行深度融合、光流、模型调用、采集、日志写盘和 HID。未经调用次数统计，不能把微基准中的热点直接等同于现网瓶颈。

### 复现实验

在仓库根目录、具有现有测试依赖的 Python 进程中运行下列片段。它只构造内存测试帧，进程退出后线程设置失效。第二轮将线程顺序改成上文列表，并将 220、20 分别改为 72、8。

```python
import time, cv2, numpy as np, platform
from tests.test_wow_leveler import _make_v2_frame
from tests.test_wow_clean_bot import _draw_minimap_arrow
from tests.test_wow_visual_generalization import _render_corridor_scene
from visor.games.wow_classic.lamp_state import decode_lamp_frame, read_minimap_facing, detect_enemy_nameplates
from visor.games.wow_classic.visual_obstacle import scan_forward_corridor, scan_doorway_opening, detect_loot_popup_slots
scenes = []
for i, layout in enumerate(("open_road", "dead_end", "wall_left_gap_right", "wall_right_gap_left")):
    f = _render_corridor_scene("elwynn_forest", layout, h=960)
    f[:180] = _make_v2_frame(x=30.2, y=67.2)[:180]
    _draw_minimap_arrow(f, 90*i)
    scenes.append(f)
    assert decode_lamp_frame(f, robust=True).v2_ready
ops = dict(lamp=lambda f: decode_lamp_frame(f, robust=True), heading=read_minimap_facing,
           plates=detect_enemy_nameplates, corridor=scan_forward_corridor,
           door=scan_doorway_opening, loot=detect_loot_popup_slots)
print(platform.python_version(), cv2.__version__, np.__version__, cv2.getNumThreads())
for threads in (cv2.getNumThreads(), 1, 2, 4):
    cv2.setNumThreads(threads)
    rows = []
    for i in range(220):
        f = scenes[i % 4]
        t = [time.perf_counter_ns()]
        for op in ops.values():
            op(f)
            t.append(time.perf_counter_ns())
        if i >= 20:
            rows.append([*np.diff(t), t[-1]-t[0]])
    a = np.array(rows) / 1e6
    print(threads, np.round(np.percentile(a, [50,95,99], axis=0), 3).tolist())
```

实现位置见 [灯条与姓名板](../visor/games/wow_classic/lamp_state.py)、[通道、门洞与拾取](../visor/games/wow_classic/visual_obstacle.py)、[场景生成](../tests/test_wow_visual_generalization.py) 和 [PC 灯条缓存路径](../scripts/wow_bot.py#L1089)。

## 二、存量经验到底记住了什么

直接读取 [experiences.json](../profiles/wow-map/experiences.json) 和 [vision_memory.json](../profiles/wow-map/vision_memory.json)。没有执行学习、蒸馏、清理或回写。按文件现状聚合，区别于旧复盘中的 113 条快照。

| 记录 | 读数 | 可作出的判断 |
|---|---|---|
| 恢复配方 | 115 条，其中 93 条零胜且有失败，22 条至少一胜。胜负字段累计 35 / 105 | 值得优先复查失败配方，不能用条目占比代替一次新决策失败的概率 |
| 无经验增长 + 清障 | 38 条，累计 0 胜 38 败 | 需要先诊断任务、资源与战斗条件 |
| 无经验增长 + 改目标 | 21 条，累计 0 胜 21 败 | 目标变更本身不足以证明进展 |
| 小范围受困 + 清障 | 10 条，累计 7 胜 6 败 | 同种动作的收益与情境有关，不宜一律禁用 |
| 小范围受困 + 改目标 | 22 条，累计 18 胜 22 败 | 应按地点与目标可达性进一步划分 |
| 视觉场景 | 180 条，uses 合计 190，wins 合计 17，fails 合计 0 | 旧记录、被淘汰条目和未结算使用不在同一口径，不能推算为 100% 成功或 17/190 成功 |
| 结构习惯 | 7 条，累计 7 胜 0 败 | 尚无法从该快照证明跨区域泛化 |

[视觉记忆结算](../visor/games/wow_classic/visual_memory.py#L539) 会删除部分失败条目。应在删除前把选择与结算写入独立、可追溯的事件记录。相同经历可能被多处记忆引用，需以事件 ID 去重。旧数据缺少共同标识时宁可单独报告。

```python
import json
from pathlib import Path
from collections import Counter, defaultdict

root = Path("profiles/wow-map")
data = json.loads((root / "experiences.json").read_text(encoding="utf-8-sig"))
groups = defaultdict(Counter)
for row in data["recipes"]:
    groups[row["anomaly_kind"], row["plan_type"]].update(
        entries=1, wins=row["wins"], fails=row["fails"])
print(len(data["recipes"]), sum(r["wins"] == 0 and r["fails"] > 0 for r in data["recipes"]))
print(groups)
memory = json.loads((root / "vision_memory.json").read_text(encoding="utf-8-sig"))
for name in ("scenes", "structural"):
    rows = memory[name]
    print(name, len(rows), [sum(r[k] for r in rows) for k in ("uses", "wins", "fails")])
```

## 三、历史长跑能说明什么

[12 月 11–13 日复盘](wow-audit-20261211-13.md) 与[机器可读汇总](wow-audit-20261211-13.json)保留了 8 个会话的事件统计。对每个会话的 events 求和，得到 25,406 次 step、8,518 次 input_result、816 个 progress_window、569 次 vlm_scout、42 次 observation_gap、43 次 bypass_result。事件数量不能等同于有效输入次数或远端请求账单。

- 复盘列出 43 次绕行中有 20 次净靠近不大于零。绕行可能必须先远离目标，验收需补充「有没有越过障碍、进入新通道、重新接上路线」。
- 任务 57 一次约 29.5 分钟没有获得文件。应分开诊断缺搜索区域、未识别目标、未成功击杀、背包满与掉落随机性。
- 跑尸案例中已离尸体约 6.76 码但未确认复活。距离减少只能作为导航证据，生命状态改变才是复活证据。

这些记录属于旧版。当前工作区未发现对应完整原始 WoW 会话和真实历史截图集，不能用它们重建完整轨迹，也不能断言问题在现版仍以相同比例发生。上一轮通过的合成回放测试可保护判断逻辑，真实画面鲁棒性需独立验收。

## 四、下一次测量应补的字段

| 要回答的问题 | 所需记录 |
|---|---|
| 玩家看到危险后多久停止移动 | 首个危险画面时间、判定时间、停止请求、实际松键回执、下一帧角色状态 |
| CPU 时间花在哪里 | 每个算子的调用次数、输入区域、命中缓存次数、耗时、进程 CPU 时间、工作集、游戏帧时间 |
| 模型有没有带来收益 | 请求原因、观察代次、响应年龄、是否采纳、替代策略、结果、消耗和失败回退 |
| 为什么重复失败 | 原任务、地点与方向、语义动作、预期变化、未达成原因、再试次数、最终恢复方式 |

只用同一单调时钟计算本机耗时。跨设备独立记录两端时钟与往返延迟，不直接相减。时间戳、动作回执或后续观测缺失时，保留「未知」样本，单列缺失率。
