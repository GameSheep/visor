# 魔兽世界野外执行器

目标部署机为 J1900。游戏状态来自原始游戏画面，OpenCV 在缩小后的画面上识别 HUD、姓名板和按钮；OCR 只读被框选的文字区域。任务文字变化后，后台调用 DeepSeek 联网查询，按其返回的候选名称核对画面里的目标框。开发 PC 使用本机窗口截图和键鼠；部署端接收视频帧并由 RP2040 输出 USB HID。两个后端使用同一套视觉决策。旧插件实验仅供历史回归测试。

## 首次校准

取得原始客户端截图后，在仓库根目录执行下列命令。用鼠标框选角色 HUD 的稳定图案、可见按钮和图标；目标名称区域和任务文字区域供 OCR 读取。任务文字区域应选单行当前目标。按 Enter 保存当前选区，Esc 跳过当前截图里没有的图案。可用其他截图继续补录。不同 UI 缩放、语言或采集画面裁剪需要重新校准。真实截图尚未提供，目前仓库没有可直接用于实机的默认模板。

~~~powershell
.\start_wow.cmd --calibrate "D:\screenshots\wow.png" --profile "profiles/wow-local"
~~~

项目环境需要 OpenCV。启用文字识别另外需要 pytesseract、Tesseract 程序和所选语言包。DeepSeek 密钥从环境变量 DEEPSEEK_API_KEY 或 VISOR_ASSISTANT_KEY 读取。查询只传校准区域识别出的任务文本。[DeepSeek 联网查询接口](https://api-docs.deepseek.com/guides/build_a_chatbot/)

## 启动

~~~powershell
# 开发 PC：等待前台游戏窗口；F12 或失焦停止
.\start_wow.cmd --profile "profiles/wow-local"

# J1900：示例使用视频设备 0 和 COM5；Linux 可替换为 /dev/ttyACM0
python -m visor.games.wow_classic.screen_runner --backend rp2040 --camera 0 --port COM5 --profile profiles/wow-local
~~~

硬件模式假定采集设备提供目标游戏电脑完整显示画面，HID 的绝对坐标与该画面对应；黑边、裁剪、跨显示器拼接需要另行校准。Ctrl+C 结束。RP2040 模式启动时先探活，串口失败会退出。J1900 采用单线程 OpenCV、默认 800 像素分析宽度、局部 OCR 和每轮 200 毫秒间隔，实际吞吐及响应时间待真机测量。

当前视觉路径支持两种模式（`--mode agent` 为默认完整野外能力模式，`--mode legacy` 保留旧极简模板策略回归）：
- **第 1 章状态与证据自检**（`state.py`）：6 大类结构化世界状态（严格保留“未知”`None`）、切区/切动作条/死亡/重登/切目标自动重建、以及 Layer 1 `EvidenceConflictMonitor` 多通道冲突检测。
- **第 2 章移动、地标与长途交通**（`navigation.py`）：镜头/角色朝向分离、世界坐标与地图百分比分存地标图、楼梯/洞口/桥面/涉水呼吸/遇墙有限次重试换入口、营地洞穴出口记忆、飞行/船艇/炉石/坐骑及路上遇敌中断。
- **第 3 章任务推理与联网研究**（`quests.py`、`research.py`）：8 类任务解析（击杀、掉落、地面物件、虚弱/活体用物、对话送信、探索限时、护送防守、命名/精英暂缓）、同区多任务合批、奖励选择、绝不自动放弃任务与 DeepSeek 结构化联网查询。
- **第 4 章纯画面感知**（`perception.py`、`vision.py`、`pixels.py`）：单线程 OpenCV 血蓝/呼吸/读条读数、目标阵营/灰名占先/精英识别、镜头平移补偿后的运动与闪光物件发现、多帧巡逻接近/远离风险评估及中英双语红字报错分类。
- **第 5~6 章战斗战术与九大职业**（`combat.py`）：营地拉怪与 7 类意外处理、三时刻技能反馈与 GCD/读条保护、Classic 全部 9 大职业打法，以及区分击杀与掉落的 `TacticComparator`。
- **第 7~8 章整备与异常恢复**（`upkeep.py`、`recovery.py`）：多尸体顺序搜尸与剥皮、验证血蓝真实上升的脱战恢复与绷带 DoT 保护、补给预留金币与合批回城、背包防误卖与换装技能依赖校验、卡死逐项排查、跑尸与灵魂医者警告、重登防重复交接及缺目标切换。
- **第 9 章总控与陌生任务验收**（`agent.py`、`acceptance.py`）：`WoWFieldAgent` 统一编排 PC 与 RP2040 后端；`run_acceptance_suite()` 提供 7 项离线验收基准（实机验证仍须使用真实本地服务器截图与现场运行证据）。

~~~powershell
# 指定职业运行完整野外能力执行器
python -m visor.games.wow_classic.screen_runner --mode agent --class-name warrior --profile profiles/wow-local

# 运行第 9 章全部 7 项离线验收与单元测试
python -m pytest -q tests/test_wow_field_manual.py tests/test_wow_screen.py tests/test_wow_classic.py tests/test_wow_live.py
~~~

## 魔兽世界经典旧世离线回放

默认代理也支持多目标 OCR、交通、商人、训练师和按角色记录战斗。命名模板、OCR 区域、角色专属路线与服务配置的完整示例见[野外手册的现场校准与运行](../../../docs/魔兽世界经典旧世野外能力手册.md#现场校准与运行)。配置含真实截图，需在运行所用的 UI 缩放和语言下采集。

在仓库根目录运行。加上 `--trace` 会逐步显示动作、任务 ID 和目标 ID。

```powershell
python -m visor.games.wow_classic northshire
python -m visor.games.wow_classic valley --trace
python -m pytest -q tests/test_wow_classic.py
```

北郡从威廉副队长起步，完成狗头人、狼肉和回音山任务，最后送信到闪金镇。试炼谷从卡尔图克起步，完成野猪、蝎尾和两步同名的萨科斯任务。

数据取自 [CMaNGOS ClassicDB 1.12.1 的固定版本](https://github.com/cmangos/classic-db/tree/04bc47631b680b99cdfeee88488dafb5e871c207/Full_DB)。routes.json 的位置依次为大陆地图 ID 和服务器世界坐标 X、Y、Z。每种生物选取一个刷新点作为离线目的地。任务排列是本项目选择的练习顺序。

planner.decide 每次消费一次观察结果，输出一个动作。kills 按任务 ID 计数，inventory 按物品 ID 计数。缺少观察值会请求重读；确认背包中没有某物品时传入 0。target 应由观察端限定为本地可接战的目标，corpse 表示该目标可拾取。奖励选取默认使用任务给出的首个选项。read_objective 可从现有 OCR 引擎读取一个已定位、已确认所属任务的计数区域。

回放的移动为无碰撞三维空间中的分步直线移动，战斗和掉落由确定性场景驱动。场景会提供一次错误目标、一次空掉落和一次移动停滞。实机接入还需采集客户端截图，校准任务区域、地图位置和键位，实测修道院门口、矿洞、山坡等路段的通行轨迹，以及近战距离、生命状态和战斗反馈。


### 前往指定地标

开发机上可运行以下命令，采集前台 WoW.exe 的像素，将通过二次画面核对的拟执行指令写入 JSONL。记录模式只观察画面，角色位移需由操作者或录像提供。

```bat
start_wow.cmd --profile profiles/wow-local --navigate-to hill --record-commands navigation.jsonl
```

实际输入沿用现有 PC 或 RP2040 后端。把示例中的 hill 换成配置中的地标 ID。在 profile.json 的 field 中配置 nodes 和有向 edges，并通过 --cue 从客户端截图校准 at:地标 和 toward:地标。前者确认所在位置，后者指向下一段道路。到达目标后退出。默认沿用点击移动。设置 field.travel_input 为 keyboard 后，地标偏离屏幕中心时短按方向键，居中时短按 W。需要跳跃的路障可校准 jump:地标。水下上浮仍使用 breath_bar。

* HUD 跨角色校准可增加 hud_support，选小地图边框上固定的缩放按钮，并校准 player_hp 和原角色 hud。只有辅助模板命中、画面出现小地图圆框、绿色血条起点与校准位置相符时启用这条补充匹配路径。
* 大地图使用 world_map、map_player 两个图案和 map_canvas 区域。map_canvas 应只框住区域地图内容。小地图旁如有坐标文字，可用 --region minimap_coords 框选。坐标导航还需 zone_text、当前角色实测的 heading:N 等朝向模板、节点 map_pct 及 field.map_aspects 中该区域横纵实际距离的比例。小地图上固定的北方标志不能作为角色朝向模板。
* danger:地标 可以标记当前有危险的下一跳。目标框显示敌对精英、骷髅或高于角色至少三级的怪物，且选中圈与路径点接近时也会避开该段。可校准 player_level 和 target_level 以读取双方等级。屏幕位置用于判断路线重叠，无法给出以码为单位的精确警戒半径。

## 外层视觉模型自动适配任意插件 UI（默认 `deepseek-flash`）

无论是原生 1.12、类大脚、pfUI、ElvUI 还是其他整合包，都可以由外层视觉模型看一次画面，自动编译成 J1900 可毫秒级执行的本地 `profile.json`（含锚点模板、OCR 区域、自适应血条/蓝条配色），后续帧完全走本地 OpenCV，不阻塞也不重复消耗 API：

```bat
:: 方式 1：用任意插件截图一次编译出 profile.json
start_wow.cmd --profile profiles/wow-bigfoot --compile-screenshot bigfoot.png

:: 方式 2：运行时按需自动编译（空目录直接冷启动，遇到未校准面板自动补录）
start_wow.cmd --profile profiles/wow-bigfoot --auto-ui --record-commands proposed.jsonl
```

默认调用 OpenCode Go 的 `https://opencode.ai/inference/go/openai/v1/chat/completions` 与 `deepseek-v4.1-flash`（读取 `OPENCODE_API_KEY`；未配置时回退到 DeepSeek 官方 `https://api.deepseek.com/chat/completions` + `deepseek-flash`，读取 `DEEPSEEK_API_KEY` 或 `VISOR_VLM_API_KEY`），也可通过 `--vlm-model` / `--vlm-url` 切换任意 OpenAI 兼容视觉模型。

百项能力的编号索引、启动作业格式、会话参数与实机验收点见[魔兽世界百项能力验收](../../../docs/魔兽世界百项能力验收.md)。

## 练级器的视觉追怪

从仓库根目录运行 `start_wow_leveler.cmd`。视野内的红色、黄色姓名板和敌对浮空名字会作为候选。程序给当前可见的候选分配短期编号，根据估计距离选择目标。游戏状态条确认目标可攻击后，程序分段转向、前进，每段后重新截图。目标离开画面后再出现，可能分配新的编号。

用现有截图检查识别和落点：

```powershell
.\.venv\Scripts\python.exe scripts/wow_leveler.py --inspect .scratch/mobs_view.png --overlay .scratch/mobs-marked.jpg
```

`visible_mobs` 中的 `x/y` 是裁剪后画面的目标点，`bearing` 是左右偏角（度），`yards` 是估计距离，`eta` 是对准后跑入近战范围的预计秒数。运行日志还记录实际发出的键和毫秒数。视野上沿附近的目标可能只有方向信息。

默认距离模型假设镜头固定、地面平坦、怪物身高相近。要在自己的镜头上标定，保持俯角和缩放，分别在两个已知距离上将同种怪物居中，记录识别点的 `y / 画面高度`。将测量值存为 JSON，然后运行 `start_wow_leveler.cmd --camera-model camera.json`。下面是参数格式示例，数值仅用于演示。

```json
{
  "measurements": {"near_y": 0.6, "near_yards": 5, "far_y": 0.4, "far_yards": 10},
  "run_yards_s": 7,
  "turn_deg_s": 180,
  "horizontal_fov": 90,
  "melee_yards": 5
}
```

`turn_deg_s` 可用小地图朝向变化除以转向按键秒数测得；`run_yards_s` 可用已知路程除以直线跑动秒数测得。坡地、镜头变化和怪物移动都会影响估计。新版状态条的近战信号优先于距离估计。
