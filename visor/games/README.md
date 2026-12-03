# 游戏适配框架与三层经验目录

`visor/games/` 按**三层职责**严格隔离，确保核心控制、导航与经验管理可跨游戏复用，单游戏逻辑不污染框架，单赛道/单场景特化不污染代码：

## 三层架构

```text
1. 通用游戏框架层（跨游戏复用：赛车 / ARPG / MMO / 刷图）
visor/games/
  control.py                  TimedKeys 按键期限、StableSignal 信号稳定性、
                              corroborated_preview_risk 风险复核、
                              ExcursionMonitor 滞回越界计数、clamp_params 参数边界夹紧、
                              ActionOutcomeTracker 动作结果与预期偏差验证、
                              EvidenceConflictMonitor 多通道证据冲突检测与谨慎模式滞回恢复、
                              build_transfer_scoreboard 跨游戏通用验收看板
  dynamics.py                 ActuatorDynamicsModel 在线“按键 → 车辆/角色运动”动力学学习
                              （分速档转向角速度、松键惯性滞后、收油/刹车减速度，跨图持久化）
  effects.py                  ObjectEffectLearner 通用“接触 → 状态变化 → 正/负效价”因果总结
                              （支持纯视觉 HSV/形状签名与实体标签、反例自撤回，跨赛道与跨游戏复用）
  navigation.py               fit_projected_loop / ProjectedLoop 2D路线拟合与曲率前瞻、
                              inner_passage 一维走廊穿缝、plateau_weight 纯追踪前瞻平台权重
  artifacts.py                GameArtifacts 游戏/场景目录隔离、load_scene_json 场景配置读取、
                              import_legacy 旧档案迁移

2. 游戏适配层（仅含特定游戏的画面解析、输入映射与物理策略）
visor/games/supertuxkart/
  driver.py                   窗口采集、SDL2 扫描码按键、小地图/HUD检测、小脑控制器与进化主循环
  feasibility.py              CornerFeasibilityShadow 弯前短期可行性影子推演与 DepartureTimelineRecorder 出界因果时间轴
  route.py                    STK quads.xml/graph.xml/scene.xml/.replay 解析与通用战术走线
  profile.py                  STKTrackProfile（读取赛道目录可选覆盖配置，零赛道硬编码）
  roadtrack.py                3D 近场路面颜色/边界跟踪
  brain.py                    本地 0.8B 决策桥接、路段记忆（熟练后自动解限）、在线几何策略

3. 场景 / 赛道数据层（代码零硬编码，所有特化配置与进化产物落盘到独立目录）
<knowledge-root>/games/supertuxkart/
  actuator_dynamics.json       跨赛道共享的“按键 → 车辆运动”动力学模型（转向角速度、松键滞后、减速度）
  object_effects.json          跨赛道共享的“物体/视觉外观 → 正/负效价”因果总结（含反例计数与适用上下文）
  corner_speeds.json           跨赛道共享的弯道安全过弯速度经验
  geometry_policy.npz          跨赛道共享的路面几何策略（干净完赛轮沉淀，新赛道开局即可复用）
  conditioned_reflexes.json    跨赛道共享的条件反射
  tracks/<track-id>/
    track_profile.json         可选：仅在该赛道确实需要差异参数时才放的覆盖项
    champion.json              该赛道独立进化的冠军参数
    learned_sectors.json       该赛道独立的分段避坑记忆
    local_road_policy.npz      该赛道独立的在线策略
    evolution_log.jsonl        该赛道进化记录
    experience/                该赛道复盘记录
    debug/                     该赛道控制轨迹与关键画面
```

## 切换到下一个赛道

无需修改任何代码，直接指定 `--track <赛道名>` 即可自动隔离目录并复用跨赛道共享策略（`geometry_policy.npz`）：

```bash
python -m visor.stk_driver --launch --track olivermath --laps 1 --rounds 3
python -m visor.stk_driver --launch --track lighthouse --laps 1 --rounds 3
python -m visor.stk_driver --launch --track hacienda --laps 1 --rounds 3
```

若个别赛道确实需要微调（例如巡航速度、斜坡门限或氮气前瞻秒数），只需在对应赛道目录放入 `track_profile.json`，绝不在共享代码里写 `if track == ...`。

## 接入其他游戏（如 ARPG / MMO / 其他赛车）

1. 在 `visor/games/<game-id>/` 下建立适配器，仅实现该游戏的画面/小地图特征提取、键位映射与目标判定。
2. 直接复用 `visor/games/` 共享原语：
   - **输入与稳态**：`TimedKeys`、`StableSignal`、`ExcursionMonitor`（统计踩红圈/出界/偏离）、`clamp_params`（进化参数安全夹紧）。
   - **2D 导航与避障**：`ProjectedLoop`（小地图路线跟踪）、`inner_passage`（穿过障碍/弹幕缝隙）、`plateau_weight`（纯追踪绕障与拾取前瞻补偿）。
   - **经验存储与隔离**：`GameArtifacts(root, "<game-id>").scene("maps", "<map-id>")` + `load_scene_json()`。
3. 跨游戏验证统一使用各自可观察的客观目标结果（完赛结算画面、房间切换、任务/击杀计数变化等）。
