# 跨地点学习与反例验证

## 旧经验能提供什么

2026 年 12 月 15 日只读检查 `profiles/wow-map/experiences.json` 的 113 条历史记录。`NO_XP_PROGRESS` 中 `clear_and_unstuck` 零胜 38 败、`set_objective` 零胜 21 败、`macro_keys` 零胜 6 败；`SMALL_AREA_STUCK` 中 `clear_and_unstuck` 7 胜 6 败、`set_objective` 18 胜 22 败。在区域 32560 的模拟未见位置 `(35.0, 63.0)`，排除 25 码内记录并按至少 25 码贪心去重后，`NO_XP_PROGRESS` 分别得到 `clear_and_unstuck` 16 处、`set_objective` 14 处、`macro_keys` 6 处零胜失败地点；`SMALL_AREA_STUCK` 没有任何策略被误标为零胜回避。去重只近似代表不同事件，旧数据缺少可靠的环境标注和绝对时间，不会改写原始经验文件。

诊断时，按最近状态归类场景（`wall_learn`、`indoor`、`vision_obstacle`、`quest_loop`、`search_patrol`、`special_state`、`general`），将 25 码去重后的跨地点策略胜负摘要（`avoid`、`proven`、`stats`）和历史零胜地点数一并提供给大模型教练。历史记录不增加本轮失败次数。

- **跨地点策略拦截与防死锁**：当大模型或离线逻辑提出某个在当前区零胜且已有至少 4 个独立其他地点失败（或跨地图零胜且已有至少 5 个独立地点失败）的策略家族，且当前位置没有本地正向证据时，优先替换为本地已验证方案、跨地点已验证的可迁移策略（仅限与坐标无关的 `switch_band(+1/-1)`、`clear_and_unstuck`、`mark_danger`、`use_hearthstone`）或未被回避的安全兜底方案。若所有候选均被回避或局部禁止，放行原建议以允许重新验证，避免永久锁死；一旦任意新验证成功，立即解除零胜回避。旧数据缺少场景标签，处于 `WALL_LEARN` 状态时不会用旧记录拦截 `clear_and_unstuck`。
- **跨地点与跨地图正向迁移**：新复核的恢复结果写入带绝对时间戳的 `PolicyMemory`（25 码地点归并、7 天过期、最多 256 条）。同区至少 3 个独立地点成功且胜点超过败点两倍（或跨地图至少 4 个独立地点成功、超过败点三倍且本区零失败），且本地无反例时，离线后备优先沿用该可迁移策略。`use_hearthstone` 在本轮失败次数不足 2 次时绝不提前晋升。当地一旦失败立即撤回偏好。

## 绕行经验如何影响下一次操作

- 任务寻路在撞墙重选路线或原路点停滞时比较 85° 横移与 125° 斜后绕行。以当前方向和风险较小的一侧计算相对角度。只学习首选侧，不记录另一侧的尝试为首选侧证据。
- 按区域、触发来源、前方开阔或阻塞或死路、坡面连续性和左右风险差分组。洞穴、入口、室内和指定通道等路径不参与。视觉特征仅为粗略分类，不能识别墙宽和完整三维几何。
- 首次正对障碍时记录观察方向（`wall` 和 `local` 触发均保留）。原地转向后，只有同一段路、同一区域、距离小于 2 码、原方向差小于 10°、间隔不超过 9 秒才可沿用初次观察。新的正面观察优先。转身后的侧面画面不能冒充初次正面观察。
- 同一组在 24 码内按地点归并，每种角度只保留最新结果。最多保存 256 条，保留 7 天。同区至少 3 个其他地点同时有横移失败和斜后成功且支持地点超过反例两倍时优先试斜后。进入陌生新地图（不同 `zone_hash`）时，若本区尚无反例，且其他地图至少有 3 处成对证据、总计至少 4 处独立胜利地点（含学成后的直接验证）且超过反例三倍，按 `cross_zone` 迁移偏好。当地横移成功或斜后失败立即撤回；新地图出现任意反例即停止本区跨图覆盖。改变的是尝试顺序，仍要通过占用格、已撞墙方向、已拒绝路线和本地失败记忆检查。
- 碰撞或回归原路点后无进展记为失败。通过原路点或回归后比离开时接近至少 1.5 码才确认成功。中途路点超时只进入短期本地记录。战斗、死亡、交互界面、丢失坐标、区域变化和过期动作取消归因。中断和原路点长期无进展分别计时。
- **宽墙沿墙延伸与防污染**：斜后绕行完成、重新朝目标走时又碰撞，且实测侧向位移至少 4 码、同侧仍有低风险缺口时，沿原墙面外偏 10°（100°）再探 9 码（留出转向余量避免贴墙擦碰），最多连续延伸 2 次。延伸进行期间暂不将首次 125° 记为反例：若延伸成功绕过宽墙，记为 `wall_extension_cleared` 而不破坏已学到的 125° 偏好（也不虚报单跳 125° 直接成功）；若延伸本身碰撞、超时或回归无进展，则正式将原 125° 记为失败（`extension_failed`），触发本地反例撤回。

## 纯视觉避障与地形绕坡习惯学习

针对实跑日志中高频出现的 `WALL_HOP`、`SLOPE_CLIMB` 与 `TERRAIN_SKIRT`，新增 `HabitMemory`（同样按 24 码归并地点、7 天过期、最多 256 条、战斗/对话/切区/瞬移中断即取消、本地反例即时撤回）：

- **`wall_hop`（高墙免跳，低坎保留）**：按视觉阻塞类别、陡坡与顶墙状态分组。起跳后 4 秒内持续按 W 前向推进 >= 1.8 码判成功；原位 2.5 码内再次卡停或转入 `SLOPE_CLIMB` / `STUCK_ESCAPE` 判失败。同区至少 3 处（跨地图至少 4 处）独立地点零胜全败且本地无胜绩时，跳过无效原地起跳直接转向脱困；开阔低坎组仍正常跳跃。
- **`slope_escape`（陡坡脱困角度迁移）**：比较首次浅转（55°/90°）与二级大转（110°）。脱困后 8.5 秒内净移 >= 5 码判成功；原位 6 码内再次卡停判失败。同区 3 处（跨地图 3 对且 4 胜）确认浅转失败、大转成功时，新地点直接从 110° 开始；本地一旦再卡立即退回浅转。
- **`terrain_skirt`（侧滑绕坡角度迁移）**：比较 `TerrainMotion` 的 78° 与 100° 绕坡角。`terrain_end` 到达判成功、超时或二次侧滑判失败。达到同区/跨图阈值后优先尝试 100°，本地失败即退回 78°。

## 如何检查运行日志

| 事件 | 重点字段 |
| --- | --- |
| `coach_prior_failures` | `kind` 和 `sites` 给出当前诊断可参考的历史零胜失败地点数 |
| `policy_override` | `original`、`chosen`、`fail_sites`、`scope` 和 `basis` 说明拦截历史零胜方案后的替代决策 |
| `policy_transfer` | `policy`、`basis`、`win_sites` 和 `fail_sites` 说明跨地点/跨地图正向策略迁移 |
| `bypass_transfer` | `basis`（含 `cross_zone`）、`support`、`against`、`preferred` 和 `chosen` 说明绕行顺序依据 |
| `bypass_lesson` | `context`、`angle`、`success`、`reason`、`extended` 和 `pos` 说明一次绕行结算 |
| `bypass_cancelled` | `interrupted` 或 `stale` 表示中断或过期，未结算成败 |
| `wall_extension` | `lateral_yd`、`bearing` 和 `count`（1 或 2）说明宽墙延伸前的横向位移与新方向 |
| `habit_transfer` | `family`（`wall_hop`/`slope_escape`/`terrain_skirt`）、`context`、`basis` 和 `chosen` |
| `habit_lesson` | `family`、`action`、`success`、`reason` 和 `pos` 说明避障习惯的实际结算 |
| `quest_bypass_verified` | `gain_yd` 是相对此次绕行出发点的距离改善，不能替代任务完成或整段路程的净进展 |
| `structural_recall` | `habit_id`、`archetype`、`mirrored`、`sim`、`sites`、`rel_deg` 说明跨皮肤/跨朝向/镜像复用的 3D 结构习惯 |
| `structural_lesson` | `habit_id`、`archetype`、`source`（`distilled`/`recall`）、`sites` 与 `gain_yd` 说明结构习惯提炼或复核 |
| `structural_evict` | `habit_id`、`reason`、`evicted` 说明结构习惯在本地遇阻后被撤回或淘汰 |
| `vision_calibrated` | `label`（0 可通 / 1 阻挡）、`reason`、`prior_risk`、`new_prob`、`pos_n`/`neg_n` 与 `ready` 说明 OpenCV 在线物理自校准 |

## 可重复验证

执行 `.venv\Scripts\python -X utf8 -m pytest -q --no-cov tests/test_wow_transfer_memory.py tests/test_wow_repeat_failures.py`。测试只向临时目录写经验，对 `profiles/wow-map/experiences.json` 的回放严格只读并校验字节未变更。

- **窄墙与跨地图模拟**：固定风险输入、已知正前方碰撞、速度 7 码/秒、转速 180°/秒，关闭 A* 与地形恢复。8 码墙同区两个镜像测试点均从 3 次方向尝试减至 1 次（约 10.26 秒降至 4.80 秒）。在训练区完成 3 次成对学习加第 4 处直接验证后，进入陌生 `zone_hash=99901` 镜像测试点同样从 3 次尝试减至 1 次，且单次新地图反例即可撤回本区迁移。
- **宽墙与封死侧翼模拟**：16 码墙在 145/180/220°/秒转速下通过一次延伸绕过，且重载后第二个 16 码墙仍优先选斜后（不再因延伸而污染退化为 85°）；26 码墙通过两次延伸绕过；侧翼封死（L 型墙角）时延伸失败会正式记为反例并撤回本地偏好。
- **纯视觉习惯与策略归纳测试**：验证高墙免跳与低坎保跳隔离、陡坡 55°→110° 迁移与本地回退、侧滑 78°→100° 迁移、战斗中断取消归因、真实 `experiences.json` 零胜三类策略识别与 LLM 拦截、炉石零失败保护、全回避防死锁与新胜解锁。

## 实跑日志追加发现与修复（第 2 轮审计）

进一步核查 `logs/wow-bot.jsonl` 与 `logs/wow-bot.jsonl.1` 的逐帧轨迹，修复了四处真实的重复犯错闭环：

1. **视觉场景记忆“僵尸召回”循环（实跑第 7110→7111 步）**：VLM 采纳目标写入 `VisualSceneMemory` 时原先未把 `entry_id` 写回 `scout_obj.memory_entry_id`，且 `no_progress` / `stuck_pocket_L2/L3` / `obstacle_unreachable` 丢弃目标时未淘汰该视觉条目；同时 `_trigger_vision_scout` 的本地记忆召回分支未在 `escape_until` / `turn_busy_until` 期间暂停，导致丢弃目标后的下一帧立刻把同一失败场景（`sc_187`）重新召回。现已在采纳时绑定 `memory_entry_id`，在全部 4 处 `goal_dropped` 路径统一淘汰并封禁对应场景 120 秒（同时避免与 `SLOPE_CLIMB` 双重扣分），并在脱困/转向窗口内禁止召回旧画面。
2. **`VISUAL_AVOID` 与 `VISION_DETOUR` 朝向互搏转圈（实跑第 7135→7144 步）**：当角色已偏离主目标时，`VISUAL_AVOID` 按 `goal_hdg + steer_deg` 设置 `vision_detour_heading`，下发按键却盲目按 `steer_deg` 的方向和角度转向，造成偶数帧右转离开绕行目标、奇数帧左转拉回目标，原地打转直至触发三级卡死。现已改为当 `dead_end` 或受阻方向与当前朝向重合时通过 `passmap.best_heading` 或 `cur_hdg + steer_deg` 真正转离障碍，并严格按 `angle_diff(cur_hdg, vision_detour_heading)` 计算下发的转向键和时长，保证两者方向完全一致。
3. **`INDOOR_SLAM` 92 步左右抽搐死锁（实跑第 2233→2255 步）**：单次转向时长上限 380ms（约 68°），未转到位时前沿在 `135°↔315°` 间跳变，导致角色在 `350°↔57°` 间反复往返 45 秒；同时 `wall_ahead` 为真时屏蔽了 `turn_spin_streak >= 5` 破局分支。现已增加有界转向目标锁 `indoor_turn_lock`（对齐至 35° 内、超时 3 秒、位移 ≥1.5 码或目标方向本身撞墙时自动释放），并在 `wall_ahead` 连续触发 5 次转向无收敛时强制清目标并大角度转向脱离（记录 `indoor_wall_escape`）。
4. **营地接近连续卡阻反复撞同一点（实跑第 801/813/825/837 步）与历史闭环出门轨迹（第 2238 步）**：`camp_abort(stalled)` 原先仅停顿 2 秒，既不横移换角也不累计卡阻换点；现已增加 `CampWatch.stall_streak`，首次受阻即横移换角，连续两次受阻直接冷却该观察点、写入 `FailureMemory` 并切换其他候选点。`IndoorTrail.recall()` 同步接入去环压缩，拒绝重放旧存档中首尾重合的闭环出门轨迹。

## 跨贴图、跨光照与镜像通用的 OpenCV 结构理解（第 3 轮升级，2026-12-16）

旧视觉体系有两个根本瓶颈：一是 `VisualSceneMemory.match_scene()` 依赖原始像素/HSV 指纹 + 同区 `zone_hash` + 同朝向（±28°），换地图、换贴图、换光照、转身或遇到左右镜像布局即彻底失效；二是 `visual_obstacle.py` 存在多处绑定暗色提瑞斯法林地的绝对亮度/偏红阈值与纯绿色室外门口判断，且 `SectorTraversabilityModel`（`visual_learner.py`）虽已写好却从未接入实跑循环。

本轮从“底层感知去换皮敏感 + 结构级经验抽象 + 物理反馈在线自校准”三层打通：

1. **纯 3D 几何结构签名与跨皮肤习惯库（`visor/games/wow_classic/visual_structure.py`、`visual_memory.py` v3）**：
   - `extract_structural_signature()` 从 9 扇区走廊与门口扫描中剥离全部颜色、贴图、绝对亮度和罗盘朝向，仅保留 9 类空间拓扑原型（`framed_doorway`、`doorway_gap`、`dead_end_wall`、`steep_slope`、`pillar_center`、`wall_with_flank`、`narrow_corridor`、`edge_wall`、`open_field`）与 15 维纯几何向量。
   - **左右镜像归一化**：自动把更开阔一侧翻到 `+右` 规范侧并记录 `mirror_sign ∈ {+1, -1}`，复用时自动按 `canon_rel_deg * mirror_sign` 还原实际左右偏角；同时将 9 扇区风险压缩为光照无关的通行占据度 `[0.30..0.75] -> [0..1]` 并容忍 ±1 扇区（约 ±11°）边缘/偏航抖动。
   - **防投毒与本地反例优先**：`StructuralMemory` 只沉淀与坐标无关的导航动作（`avoid_terrain`、`exit_door`、`road_explore`，拒绝 `quest_npc`/`mob_camp` 与 `open_field` 噪声），必须在至少 2 个相距 ≥24 码的独立地点经真实位移验证后才允许跨地图/跨皮肤迁移；新地点一旦在 `SLOPE_CLIMB` / `VISUAL_AVOID_DEAD_END` / `no_motion` / `goal_dropped` 失败，立即写入本地 `fail_sites`（1 小时 TTL）撤回复用。持久化并入 `vision_memory.json`（v3，兼容读取旧 v1/v2）。
2. **OpenCV 感知去提瑞斯法硬编码（`visor/games/wow_classic/visual_obstacle.py`）**：
   - 引入相对地面亮度缩放 `bright_scale = clip(foot_l / 48, 1.0, 2.6)` 与亮区对比度缩放 `grad_scale = clip((foot_l / 82)^0.70, 1.0, 1.75)`（在提瑞斯法/艾尔文等正常暗中色调地图精确保持 `1.0`，零破坏历史截图回归；在强光沙漠/雪地自动放宽纹理噪声阈值避免平地误报成墙）。
   - 用无符号 Lab 色度差 `hypot(u_l1 - fm1, u_l2 - fm2)` 替代单一偏红判据，16 维扇区特征改用相对地面亮度比和色度对比度；`scan_doorway_opening()` 升级为绿地或高亮室外门洞通用检测（支持黄沙、白雪等非绿室外出口）。
3. **OpenCV 在线物理自校准接入主循环（`visual_learner.py`、`clean_bot.py`、`scripts/wow_bot.py`）**：
   - 为 `SectorTraversabilityModel` 增加有界 L2-SGD `online_update()` 与双边就绪门禁 `ready`（须同时累积至少 3 正 3 负真实物理样本才生效，残差严格限制在 `±0.18`）。
   - `CleanBot` 在稳定直线行走期间锚定中心扇区 16 维特征：无转向直走推进 ≥2.6 码记为可通（`label=0`），按 W 顶墙无位移（`wall_pin` / `wall_stuck` / `wall_push` / `quest_contact`）记为阻挡（`label=1`）；战斗、死亡、交互界面、切区、瞬移或转向 >15° 立即作废不归因，同点 2 码内 6 秒防重复刷权重。模型由 `scripts/wow_bot.py --sector-model` 自动加载与保存（默认 `profiles/wow-map/sector_model.npz`）。

### 第 3 轮验证结果与边界

- **专项测试**（`tests/test_wow_visual_generalization.py`，8/8 通过）：
  - 四种差异极大的合成生态皮肤（暗紫提瑞斯法、高亮黄沙贫瘠之地、高亮白雪丹莫罗、翠绿艾尔文森林）及左右镜像布局下，`scan_forward_corridor()` 全部正确分辨开阔路、死路、左侧墙/右侧墙，`tirisfal_dark` 到其他皮肤及镜像的结构相似度均 ≥0.85；非绿沙漠/雪地门口 `scan_doorway_opening()` 全部检出。
  - 负对照确认 `wall_with_flank`、`pillar_center`、`narrow_corridor`、`dead_end_wall` 不会错误混同。
  - 端到端 `CleanBot` 跨区/跨皮肤/跨朝向/镜像复用测试：在暗紫 32560 区朝北（0°）两个独立点学到 `+52°` 绕墙后，持久化重载到全新 99005 区高亮黄沙、朝西南（225°）且左右镜像的场景中，原像素记忆完全未命中，结构记忆零 Token 召回并自动镜像为 `-52°`（目标航向 173°）；本地失败后立即撤回且不影响远处其他点。
  - 在线自校准测试确认战斗/转向中断零误学、3 正 3 负前不激活、激活后风险修正方向正确且严格不超过 `±0.18`、`.npz` 读写一致。
- **真实 WoW 截图换皮+镜像压力复测**（只读 24 张受阻实机帧：10 张仓库 `tests/fixtures/frames/*.png` + 14 张 `logs/debug-frames/raw/*.jpg`）：
  - 色相旋转 +65°/+110°、亮度放大 1.7x~1.8x +35~+42 后，`center_blocked` 保持率 **24/24（100%）**；
  - 换皮同向匹配：新结构记忆（≥0.85）**15/24** vs 旧像素记忆（≥0.87）**2/24**（跨区为 **0/24**）；
  - 换皮 + 3D 视口左右镜像（保持 UI 位置不变）：新结构记忆 **13/24** vs 旧像素记忆 **0/24**。
- **全量回归**：696 项常规 WoW + 平台学习测试通过（1 项因缺 `pytesseract` 跳过）、2 项 `test_wow_virtual_soak.py` 虚拟长跑测试通过，合计 **698 passed, 1 skipped**；`profiles/wow-map/` 全部历史文件只读未改动。
- **边界说明**：上述数字与场景均为离线合成、实机截图换皮回放与虚拟模拟验证，尚未在多张真实新地图客户端实跑中验证实机植被遮挡、动态 NPC/玩家穿行与跨地图长期自校准收敛效果；另外换皮压测中仍有约 38%~46% 复杂遮挡帧因边缘扇区跨阈值而未达 0.85 结构匹配（会安全退回实时 OpenCV / VLM 兜底，而非盲目误召回）。

## A+B+C 多模态视觉架构融合（第 4 轮升级，2026-12-16）

针对单张静态 2D 截图 OpenCV 启发式“既看不懂室外地图、又看不懂真实 3D 深度与连续运动”的根因，新增四套解耦模块并接入 `CleanBot` 与 `scripts/wow_bot.py`，实现 **室外小地图 2D 全局（A）+ 连续视频流光流 3D（B）+ 异步单目深度 3D ONNX（C）** 的多模态融合与低配硬件自动降级：

1. **A 层：室外小地图 2D 自学习读图与 360° 避障寻路（`visor/games/wow_classic/minimap_nav.py`）**：
   - 复用 WoW 1.12 153×153 圆形小地图裁切与 UI 悬停提示框屏蔽，使用外环地形区（`r=20..66px`，严格避开中心玩家箭头）过滤空白占位图与室内黑底图（室内仍交由 `IndoorMinimapSLAM`）。
   - 提取 8 维按当前小地图对比度自适应归一化的外观特征（Lab 相对中值/方差、饱和度、边缘、局部纹理、黑帽山脊、蓝水特征）与零样本结构先验；通过真实 GPS 走过的后方像素（`label=0`）和撞墙/溺水时前方像素（`label=1`）在线训练每区平衡回放分类器 `ZoneMinimapModel`（`--minimap-model`，默认 `profiles/wow-map/minimap_model.json`）。
   - 投射 36 条 360° 罗盘射线（3px 身体宽度，最远 ~38 码）测净空并同步写入世界坐标 `PassabilityMap`；目标直线受阻时运行 51×51 2D Dijkstra 规划绕行航向（5~18ms/帧）。
2. **B 层：连续视频流光流 / 运动视差 3D 感知（`visor/games/wow_classic/visual_flow.py`）**：
   - 使用 OpenCV `DISOpticalFlow`（160×90，~0.8ms/帧，PC 与 J1900 均实时可用）分析相邻帧连续运动：
     - 纯镜头旋转（均匀水平流或转向窗口）直接抑制，零误报；
     - 直线前进时计算 9 扇区相对扩张中心（FOE）的碰撞倒计时 TTC 与地面/高层视差违背（纯运动几何，零颜色/贴图依赖）；
     - 结合帧间瞬时 GPS 速度门禁（`>=2.5 码/秒`时不误报），无位移顶墙或纯横向贴墙侧滑在 2 帧（~180ms）内快速报 `wall_contact` / `wall_slide`。
3. **C 层：异步单目 3D 深度 ONNX 引擎（`visor/games/wow_classic/visual_depth.py`）**：
   - 接入 27.3 MB 量化版 `Depth Anything V2 Small` ONNX（`models/depth_anything_v2_small_quantized.onnx`，不入库，已加入 `.gitignore`，支持 `--depth-model` / `--no-depth`），在单槽非阻塞后台线程按正方形 224×224 推理（Ryzen 7 8745H CPU 实测 **95~101ms / ~10Hz**，主循环零阻塞；缺失权重、未装 `onnxruntime` 或实测持续超时 >450ms 时自动降级关闭）。
   - 将相对逆深度图转为纯 3D 几何：拟合前景地面平面、计算墙面垂直突出度、尺度无关的垂直景深衰减失效（精准识别贴脸满屏无天空陡崖）与前方悬崖落差检测；对实机帧大幅换色换亮（色相+90°、亮度 1.7x+35）保持 0.993 深度相关、9 扇区最大偏差仅 0.102。
4. **统一融合层与全量回归（`visor/games/wow_classic/visual_fusion.py`、`clean_bot.py`、`scripts/wow_bot.py`）**：
   - `fuse_visual_corridor()` 将 A+B+C 与原 OpenCV 走廊扫描融合为标准 `VisualCorridorScan`（深度高置信墙体可补齐光滑墙体盲区、深邃开阔谷道可消除泥草地误报、无深度时自动降级为 A+B 融合；静态单帧无附传感输入时原样透传）。
   - **6 张真实 WoW 实机帧离线对比（只读 `logs/debug-frames/raw/`）**：
     - 山谷开阔帧（`0011453`）：旧 OpenCV 误报 `0.90` 阻挡 → 融合后降至 `0.34`（放行，深度 `0.00`、小地图前方净空 `22.0 码`）；
     - 开阔草地帧（`0011850`）：保持 `0.09` 放行（深度 `0.02`、小地图净空 `38.2 码`）；
     - 4 张崖壁阻挡帧（`0011657`/`0012138`/`0012498`/`0000184`）：融合后全部稳定判阻挡 `0.79~0.85`（深度 `0.86~0.94`，小地图零样本净空全部收缩至 `5.8~6.9 码`）。
   - **全量回归**：新增 `tests/test_wow_multimodal_vision.py`（4/4 通过，含实机深度后台线程与小地图学习验证）；常规 WoW + 平台学习全套 **700 passed, 1 skipped**，虚拟长跑 `tests/test_wow_virtual_soak.py` **2 passed**，合计 **702 passed, 1 skipped, 0 failed**；`profiles/wow-map/` 全部文件未改动。
   - **边界说明**：当前验证覆盖合成场景、6 张实机帧离线基准、实机深度异步线程与离线虚拟长跑，尚未在真实在线客户端长时间实跑中评估多线程 CPU 占用、复杂野外树冠/栅栏细杆与跨多张新地图的长期小地图在线收敛表现。

## 209 张人工标注全量复查与第 5–6 轮调优（2026-12-16）

对用户此前逐张标注的两份反馈文件（`logs/wow-review-feedback-20261215-round1.json` 65 张 + `logs/wow-review-feedback.json` 144 张，共 **209 张不重复实机截图**，只读不修改反馈文件与 `profiles/wow-map/`）进行了全量多模态复测，并按暴露出的具体问题分两轮定向修复：

1. **第 5 轮（深度树冠误报 + 安全优先融合 + 门框后退通道保护）**：
   - `visor/games/wow_classic/visual_depth.py`：垂直景深衰减失效判崖壁增加 `d_mid >= 0.34 or global_flat_wall` 约束，消除林间上方垂悬树冠把开阔草地误判成满屏墙体（`0011699` / `0012117` / `0012220`）。
   - `visor/games/wow_classic/visual_fusion.py`：改为安全优先非对称融合（高置信深度/光流/小地图增补阻挡；仅在深度 `<=0.08` 且室外小地图净空 `>=20 码` 时放行 OpenCV 泥草地误报），并新增 `preserve_door_gap` 在 `need_backstep=True` 时完整保留 3D 门洞低风险出口扇区（`wow-chapel-center*` 4/4 保持 `need_backstep=True`、转向 `+33°..+36°`）。
2. **第 6 轮（小地图箭头去偏 + 淡化中立怪血条 + 贴脸 NPC/近战目标语义 + 复核工作台接入）**：
   - `visor/games/wow_classic/lamp_state.py`：
     - `read_minimap_facing()` 在检测到暗蓝旋转枢轴时改用纯几何距离权重 `kd^2`（去除亮斜面灰度加权 `kg`），且模板相关性改为匹配含暗斜面的完整箭头 `scomp`（消除此前因半边亮斜面模板牵引导致的系统性 ~3°–4.6° 逆时针偏移；56 张「朝向仍不准」图中 48 张可见箭头全部精准过尖端、其余 8 张时钟遮挡均由 `minimap_occluded=True` 100% 识别）。
     - 新增 `dim_neutral_bars()`（C++ SIMD `cv2.inRange` + 暗边框 + 固定名条纵横比门禁），补齐“选中目标后其余未选中中立怪黄色血条变淡发暗（约 60% 透明度）”漏检；在全部 209 张图中命中 4/4 真中立怪淡化血条（含用户标注的 `wow-ctm-test-0.png`、`wow-zombie-loop-115.png`），**零误报**。
   - `visor/games/wow_classic/screen_state.py` 与 `clean_bot.py`：
     - 扩展 `_detect_target_ring()` 支持友方目标绿色地面光圈，在 `ScreenContext` 中新增 `friendly_ring_close`、`near_quest_npc`、`near_attackable_mob`、`near_mob_rel_deg` 字段（保持原有 `ui_modal` 枚举 100% 向后兼容）；通过 `320×240` 低开销预筛（仅命中候选时才执行全分辨率复核），209 张实机帧平均耗时压低至 **5.20 ms（中位数 2.98 ms）**。
     - `CleanBot._plate_list()` 同步接入 `dim_neutral_bars()`，使战斗/追踪逻辑也能看见未选中淡化中立怪。
   - `tools/wow_review_workbench.py`：接入延迟加载的 A+B+C 多模态融合（`_scan_corridor_multimodal`）、淡化中立血条绘制以及贴脸友方 NPC / 近战可攻击目标提示条，复核视图与运行期判定对齐。
3. **209 张标注图最终复测与全量回归**：
   - **「这里应判阻挡」（53 张）**：历史旧版 `21/53` → 上次复核 `42/53` → 当前 A+B+C 融合 **`53/53 (100%)`**。
   - **「approve 原判可通」（63 张）**：保持 **`63/63 (100%)`** 零回归。
   - **「approve 原判阻挡」（44 张）**：保持 `40/44`（与纯 OpenCV 一致；其中 2 张为已拦截的 `world_map` 世界地图弹窗）。
   - **新增语义精准率（209 张全量）**：`near_quest_npc` 命中 `5/5`（`wow-awakening-dialog-before`、`wow-chapel-npc-02-after`、`wow-exit-turn-0`、`wow-chapel-walk-01-before`、`wow-map-close-after`）、`friendly_ring_close` `3/3`、`near_attackable_mob` `10/10`（含 `wow-ctm-test-0`、`wow-zombie-loop-115`、`wow-combat-close-1/3` 等），全部 **0 误报**。
   - **全量回归**：在 `tests/test_wow_multimodal_vision.py` 新增第 6 轮专项回归测试（5/5 通过）；常规 WoW + 平台学习全套 **701 passed, 1 skipped**，虚拟长跑 `tests/test_wow_virtual_soak.py` **2 passed**，合计 **703 passed, 1 skipped, 0 failed**；`profiles/wow-map/` 与用户标注文件全部未改动。
   - **边界说明**：8 张被插件时钟弹窗（`4:22–4:24 PM`）完全盖住小地图中心的帧无法透过遮挡读取箭头，只能通过 `minimap_occluded=True` 显式标出并交由 GPS/航迹推算兜底；以上结果均为 209 张静态实机截图离线核验与离线单测/虚拟长跑结果，尚未接入真实在线游戏窗口进行长时间实跑测试。

8. **2026-12-18 第 7 轮网络公开多地貌实机视频自监督学习与跨分辨率/跨皮肤泛化验证**：
   - **背景**：为减少对玩家每日有限游戏时间的消耗，直接从公开网络获取 4 段完全未见过的 1280×720（16:9，非默认 UI 缩放）WoW Classic / Turtle WoW 1.12 实机升级视频（共 6+ 分钟，覆盖 4 种全异地貌与不同插件布局），并构建纯视频自监督评测管线 `tools/wow_online_video_learn.py`（无需 VisorField 插件与键盘日志，直接通过小地图 `phaseCorrelate` 地形滚动速度 + 箭头角速度 + 光流前向速度反推“人类顺畅直行”真值，自动导出误判拼图复核）：
     - `logs/online_videos/mulgore_plains.mp4`（90s，莫高雷绿草原 + 高大牛头人 + 小缩放 UI）
     - `logs/online_videos/dun_morogh_bili.mp4`（95s，丹莫罗白雪地 + 雪松树 + 16:9 Questie 世界地图）
     - `logs/online_videos/elwynn_forest_bili.mp4`（95s，艾尔文森林金光花海 + 任务弹窗 + 北郡修道院门洞/台阶）
     - `logs/online_videos/barrens_desert_bili.mp4`（90s，Turtle WoW 1.12 贫瘠之地红雾沙漠 + 十字路口密集插件图标）
   - **发现的真实跨皮肤/跨分辨率缺陷与根治**：
     1. **16:9 / 自定义 UI 缩放 + 白雪底色小地图箭头失效**（`visor/games/wow_classic/lamp_state.py`、`visor/games/wow_classic/minimap_nav.py`）：原坐标硬编码 4:3 默认缩放 `(w-106.5s, 115s)`，在莫高雷与贫瘠之地召回率仅 `0.0%–1.1%`；且白雪地形下白色箭头与雪地连通溢出色块上限。新增 `locate_minimap_circle()`（右上象限 Hough 自动锁圆并抑制过大半径误匹配）+ 同步接入 `OutdoorMinimapNavigator` + 小缩放压缩容差（`scale < 0.85`）+ 亮白雪地/浅沙底色下的**黑色 1px 描边环封闭提取**。
     2. **16:9 世界地图漏检 & 红雾沙漠误报系统菜单/死亡弹窗**（`visor/games/wow_classic/screen_state.py`）：丹莫罗 16:9 Questie 世界地图漏检 `90/90`，贫瘠之地低对比红雾误报 `game_menu`/`death_popup` 共 `15` 帧。补齐 16:9 居中羊皮纸+顶部黑栏 `world_map` 识别，并增加低色度中性暗边校验消除红沙漠误报。
     3. **三模态动态视频共识减噪与单目雾霾幻觉否决**（`visor/games/wow_classic/visual_fusion.py`）：在**严格仅限实时视频确认顺畅步行**（`flow.motion_kind == "walking"`、`contact_streak == 0`、`flow.center_risk <= 0.32`，静态截图完全不受影响）前提下：
        - 当深度确认前方空旷（`dr <= 0.24, closeness <= 0.42`）且光流顺畅步行（含 `need_backstep` 误触与建筑屋顶下暗色真实门洞 `DARK + dr<=0.10 + closeness<=0.18`）时，解除跨地貌花海/雪地/高大角色触发的 2D OpenCV 假阻挡；
        - 当 OpenCV 确认全空旷（`cr <= 0.16, OPEN`）且光流顺畅步行无撞墙膨胀（`fr <= 0.42`）时，否决单目深度在纯色红雾沙漠中产生的 `global_flat_wall` 假死胡同幻觉（静态图或真实撞墙/逼近时仍保留深度兜底）。
   - **4 地貌前后对比实测（`logs/online_videos/eval/` → `eval_after/` → `eval_v3/`，全部零朝向跳变 `hdg_glitches=0`）**：
     - **莫高雷草原 (`mulgore_plains.mp4`)**：朝向召回 `1.1% → 42.2%`，室外小地图锁圆 `83.9% → 100.0%`，顺畅直行融合误判阻挡 `50.0% → 28.8%`（对比纯 OpenCV `48.5%`）。
     - **丹莫罗雪地 (`dun_morogh_bili.mp4`)**：16:9 世界地图检出 `0 → 90 帧`（100%），雪地小地图朝向召回 `20.4% → 45.4%`（剔除 90 帧世界地图后可玩画面达 `68.0%`），融合误判阻挡 `57.9% → 48.6%`（剩余以真实贴脸雪松树 `d=0.91–1.00` 为主）。
     - **艾尔文森林 (`elwynn_forest_bili.mp4`)**：朝向召回 `60.6% → 63.1%`，顺畅直行融合误判阻挡由纯 OpenCV `96.2%` / 初版融合 `87.1%` 降至 **`53.8%`**（含北郡修道院台阶与门洞通行恢复；剩余含片头飞越过场镜头与室内 NPC 墙壁）。
     - **贫瘠之地红雾 (`barrens_desert_bili.mp4`)**：误报弹窗 `15 帧 → 0 帧`，朝向召回 `0.0% → 17.7%`（十字路口其余帧箭头被 6 个 Questie `!/?` 图标完全遮盖，返回 `None` 保持零跳变），顺畅直行融合误判阻挡 `54.8% → 38.6%`。
   - **回归核验**：
     - 209 张提瑞斯法林地人工标注全量复跑（`eval_review_209.py`）：**零退化**（`这里应判阻挡` **53/53**，`approve 原判可通` **63/63**，`朝向仍不准` 变化 ≥8° **0/56**，`near_quest_npc` **5/5**、`friendly_ring_close` **3/3**、`near_attackable_mob` **10/10**）。
     - 在 `tests/test_wow_multimodal_vision.py` 新增 `test_round7_cross_biome_online_video_generalization` 专项单测；全套 WoW + 平台学习非长跑测试 **707 passed, 1 skipped, 0 failed**；`profiles/wow-map/` 与用户标注文件未改动。
   - **诚实边界**：网络视频非常适合低成本发现并修复跨地图、跨皮肤、跨分辨率/UI 缩放的纯视觉泛化缺陷，但无法提供玩家本人的实时按键、右键镜头灵敏度系数及 `VisorField v3` 闭环数据；后续若方便，仍可用 `record_wow_demo.cmd` 录一段 2–3 分钟个人操作做个性化控制校准。

9. **2026-12-18 第 8 轮升级阶段与十字路口专项网络视频实测（Batch 2，5 段 7.5+ 分钟）**：
   - **新增 5 段中前期升级实况（`logs/online_videos/leveling_batch2/`，全部 1280×720）**：
     - `crossroads_barrens_bili.mp4`（95s，Turtle WoW 十字路口周边：对抗疾病/野猪人的袭击/十字路口的补给）
     - `crossroads_questing_yt.mp4`（90s，60fps 纯净无解说怀旧服十字路口做任务刷怪）
     - `loch_modan_bili.mp4`（95s，洛克莫丹 12–18 级：左侧任务对话框、窗口化世界地图、野外战斗、室内拾取）
     - `silverpine_forest_bili.mp4`（90s，亡灵贼幽暗城通道 → 银松森林夜间石拱长廊、木桥与窗口地图）
     - `westfall_leveling_bili.mp4`（90s，西部荒野 14–19 级：16:9 侧黑边世界地图、哨兵岭、金色麦田）
   - **新暴露的 4 类升级期真缺陷与修复**：
     1. **光流中心扇区参考速度被静态角色自身拉低**（`visor/games/wow_classic/visual_flow.py`）：中心扇区（3–5）位于角色身体上方，原逻辑直接取中心底部光流作为地面参考速度，静态角色身体导致 `lo_p70` 塌陷，从而在空旷草原/长廊直行时频繁虚报 `fl_r ≈ 0.51`。改为从左右无遮挡地面条带（`x < 56` 与 `x > 104`）提取基准前景地面速度 `side_ground_p70`。
     2. **16:9 侧黑边世界地图 & 居中窗口化世界地图漏检，且贫瘠之地金黄沙地把 `quest_dialog` 误报 59 次**（`visor/games/wow_classic/screen_state.py`）：补齐 16:9 侧黑边世界地图（`side_dark >= 0.85` + `top_bar_hi >= 0.55`）与居中窗口化世界地图（`win_p - out_p >= 0.34` + 深色标题栏）；在 `quest_dialog` 中加入羊皮纸内深色墨迹文字密度（`left_ink >= 0.07`）与左/中对比校验，彻底消除贫瘠之地黄土误判，并补齐 16:9 小缩放窄任务框检测。
     3. **红土背景 720p 压缩冲淡小地图蓝点**（`visor/games/wow_classic/lamp_state.py`）：贫瘠之地红土底色下 4:2:0 色度下采样把 3×3 深蓝轴心冲成中性深灰（`b-r ∈ [-6..+2]`）。在 `scale < 0.85` 小缩放且位于圆心 9.5px 内、背景非暗室（`bg_med >= 80`）时，增加紧凑低色度暗轴兜底，保持零跳变。
     4. **俯角草原与幽暗城深拱门通道三模态放行**（`visor/games/wow_classic/visual_fusion.py`）：在实时顺畅步行共识下放宽俯角草地 `preserve_door_gap` 误触覆盖与深退缩室内拱廊（`dr <= 0.08, cls <= 0.14`）及平缓坡地（`cr <= 0.42, OPEN`）的单目误报。
   - **Batch 2 前后实测对比（全部零朝向跳变 `hdg_glitches = 0`）**：
     - **十字路口周边 (`crossroads_barrens_bili.mp4`)**：朝向召回 **`0.4% → 48.7%`**，假 `quest_dialog` 误报 **`59 帧 → 4 帧`**（-93%），直行融合误判阻挡 **`32.8% → 25.0%`**。
     - **十字路口纯净实况 (`crossroads_questing_yt.mp4`)**：直行融合误判阻挡由纯 OpenCV `93.5%` / 修复前融合 `41.9%` 降至 **`12.9%`（仅 4/31 帧）**，假弹窗 `1 → 0`（注：原视频主播 `Alt+Z` 隐藏了 UI，无小地图）。
     - **洛克莫丹 12–18 级 (`loch_modan_bili.mp4`)**：16:9 小缩放 `quest_dialog` 检出 **`0 → 36 帧`**，居中窗口化 `world_map` 检出 **`0 → 7 帧`**，光流假撞墙 `1 → 0`。
     - **幽暗城/银松森林 (`silverpine_forest_bili.mp4`)**：居中窗口化 `world_map` 检出 **`0 → 13 帧`**，朝向召回 `62.4% → 63.5%`，直行融合误判阻挡 **`62.7% → 48.0%`**。
     - **西部荒野 14–19 级 (`westfall_leveling_bili.mp4`)**：16:9 侧黑边 `world_map` 检出 **`0 → 69 帧`**，朝向召回 **`39.6% → 61.1%`**（剔除 69 帧世界地图后可玩画面达 **`82.1%`**）。
   - **回归核验**：209 张提瑞斯法人工标注复跑 **零退化**（`53/53` 阻挡、`63/63` 可通、`0/56` 朝向偏移）；在 `tests/test_wow_multimodal_vision.py` 补全 5 项升级期专项断言；全套 WoW + 平台学习非长跑测试 **`707 passed, 1 skipped, 0 failed`**；`profiles/wow-map/` 未改动。

10. **2026-12-18 第 9 轮中后期高难地貌与骑马实况测试（Batch 3，5 段 7.5+ 分钟）**：
    - **新增 5 段中后期练级实况（`logs/online_videos/leveling_batch3/`，全部 1280×720）**：
      - `duskwood_night_bili.mp4`（95s，暮色森林夜色镇：暗夜浓雾、进出旅馆门洞、Leatrix 无顶栏世界地图）
      - `dustwallow_marsh_bili.mp4`（95s，尘泥沼泽蕨墙村：4:3 黑边录屏、泥潭石塔多怪战斗与护送）
      - `felwood_bili.mp4`（92s，费伍德森林：骑马高速穿越腐化丛林/倒木 + 无顶栏全高世界地图）
      - `thousand_needles_bili.mp4`（92s，千针石林闪光平原：亮蓝白盐滩 + 16:9 大缩放任务弹窗）
      - `ungoro_jungle_bili.mp4`（90s，安戈洛环形山水晶洞：暗洞冰甲法师 + 室内小地图 + 16:9 双栏任务日志）
    - **新暴露的 4 类真缺陷与修复**：
      1. **骑马/高速直行时平地纯向下滚动触发光流中心 TTC 假碰撞**（`visor/games/wow_classic/visual_flow.py`、`visor/games/wow_classic/visual_fusion.py`）：中心扇区（3–5）距离光流膨胀中心仅 `~13px`，高速骑马时下方平地滚动即把 `ttc` 压到 `0.44~0.66s` 虚报 `fl_r=0.58`。利用 3D 射影几何特性：真实逼近墙面会在地平线上方（`y=4..22`）向上膨胀（`top_out > 0`），而平地滚动纯向下导致 `top_out <= -0.10`；同步在融合层阻止无接触步行光流覆盖 3D 深度已确认空旷的通道（J1900 无深度或真实碰撞仍全额生效）。
      2. **Leatrix Maps 类无黑顶栏大号全高世界地图漏检，并防 4:3 视频黑边假阳性**（`visor/games/wow_classic/screen_state.py`）：新增左右双直边窗口边界（`l_vcol/r_vcol >= 0.78`）+ 中心/边缘羊皮纸差值检测，同时严格校验非 4:3 两侧纯黑视频黑边（`min(l_pblk, r_pblk) < 0.60`）且底部技能栏被覆盖（`b_bar_std < 46.0`），彻底杜绝尘泥沼泽/安戈洛 4:3 黑边录屏误报。
      3. **16:9 双栏任务日志漏检**（`visor/games/wow_classic/screen_state.py`）：补齐左暗列表（`ql_l_dk >= 0.65`）+ 右带墨迹羊皮纸（`ql_r_p >= 0.45, ql_r_ink >= 0.08`）双栏 `quest_log` 检测。
      4. **16:9 大缩放左任务弹窗漏检**（`visor/games/wow_classic/screen_state.py`）：放宽底部接受/完成按钮搜索带（`0.58..0.82`）并支持高墨迹左框+暗右边校验。
    - **Batch 3 前后实测对比（全部零朝向跳变 `hdg_glitches = 0`）**：
      - **暮色森林暗夜 (`duskwood_night_bili.mp4`)**：直行融合误判阻挡 **`52.9% → 31.2%`**，光流假撞墙 `1 → 0`，无顶栏世界地图 **`0 → 44 帧`**。
      - **费伍德骑马 (`felwood_bili.mp4`)**：直行融合误判阻挡 **`31.8% → 25.0%`**，朝向召回 **`80.0%`**，室外锁圆 **`100.0%`**，无顶栏世界地图 **`0 → 17 帧`**，地图误报任务框 `4 → 1`。
      - **千针石林闪光平原 (`thousand_needles_bili.mp4`)**：朝向召回 **`97.4%`**，直行融合误判阻挡 **`0.0%`**（纯 OpenCV 为 `50.0%`），16:9 大缩放任务弹窗 **`0 → 30 帧`**。
      - **尘泥沼泽 (`dustwallow_marsh_bili.mp4`)**：朝向召回 **`97.8%`**，直行融合误判阻挡 **`0.0%`**，4:3 黑边世界地图假阳性清理干净（`95 → 17` 仅保留真实地图帧）。
      - **安戈洛水晶洞 (`ungoro_jungle_bili.mp4`)**：暗洞室内小地图朝向召回 **`84.1%`**，直行融合误判阻挡 **`0.0%`**，16:9 双栏任务日志 **`0 → 30 帧`**，4:3 黑边世界地图假阳性 **`43 → 0`**。
    - **累计跨批统计（3 批共 14 段不同地貌/客户端实况，21+ 分钟）**：全 14 段视频朝向跳变全部为 **`0`**；209 张提瑞斯法人工标注复跑 **零退化**（`53/53` 阻挡、`63/63` 可通、`0/56` 朝向偏移）；全套 WoW + 平台学习单测 **`707 passed, 1 skipped, 0 failed`**，最新 30 项屏幕/多模态/回放专项单测 **`30 passed in 7.09s`**；`profiles/wow-map/` 未改动。

11. **2026-12-18 建立持续增长的全量多地貌图片回归库（`209 → 565` 张，15 张地图）**：
    - **工具落地**：
      - `tools/wow_build_video_benchmark.py`：增量扫描 `logs/online_videos/`（或自定义录屏目录），按严格同帧号（`frame_idx`）对齐抽取 7 类去重关键帧（`smooth_walk_open`、`modal_world_map`、`modal_quest_dialog`、`modal_quest_log`、`no_modal_hard_neg`、`heading_stable`、`combat_or_quest_cue`），主图以**无损 PNG** 落盘至 `logs/video_benchmark/frames/<视频名>/`（避免默认 JPEG 4:2:0 二次压缩破坏 720p 小地图箭头与细任务框边线），并为直行帧配对保存 `0.33s` 前帧到 `logs/video_benchmark/prev_frames/` 供光流与三模态融合复测；默认追加模式自动跳过已入库视频并永久保留 `human_verified=True` 人工纠偏。
      - `tools/wow_eval_all_benchmarks.py`：一次命令统一回归**全部 209 张提瑞斯法人工标注 + 全部视频抽取图库**（当前合计 **565 张**，耗时约 `73s`），支持 `--save-baseline` 保存 `logs/video_benchmark/baseline_metrics.json` 与 `--check-regression` 自动拦截退化。
    - **首轮全量 565 张实测基线（`209` 人工标注 + `356` 张来自全部 14 段视频）**：
      - `[A] 提瑞斯法人工标注（209 张）`：`这里应判阻挡` **53/53**，`approve 原判可通` **63/63**，`朝向偏移>=8°` **0/56**，未遮挡丢失 **0**，语义命中 `5/3/10`。
      - `[B] 14 段多地貌视频图库（356 张）`：平滑直行假阻挡由纯 OpenCV `57.9% (77/133)` 经三模态融合降至 **`40.6% (54/133)`**；弹窗召回 **`41/44 (93.2%)`**（`quest_dialog 15/15`、`quest_log 3/3`、`world_map 23/26`，余 3 项为已锁定人工核对的 4:3 组合地图/局部放大地图待攻克样本）；难负样本误报弹窗 **`1/63 (1.6%)`**；小地图稳定朝向 **`90/90 (100.0%, drift=0)`**；战斗血条/任务感叹号 **`56/56 (100.0%)`**。
    - **单测验证**：新增 `tests/test_wow_video_benchmark.py`（覆盖增量追加、`human_verified` 保护、全量评测与退化拦截），与 `tests/test_wow_multimodal_vision.py` 一并全部通过；`profiles/wow-map/` 未改动。
