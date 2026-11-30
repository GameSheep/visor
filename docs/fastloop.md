# 快环：连续控制与按压时长

刷图链路是 2fps 采集、1Hz 决策，对 ARPG 够用；赛车、动作类游戏不行——
一帧 500ms，修正永远晚半拍。快环把「看画面 → 打方向」拆成一条独立的
15~30Hz 闭环，和慢环（FSM、模型复盘）解耦。

```
30fps 采集 ──► 观测(横向误差/航向/速度) ──► 控制器 ──► {key, hold_ms}
                                                      │
                                              key_down → 精确等待 → key_up
```

## 为什么是「按压时长」

键盘转向不是「按一下转固定角度」，而是按住期间持续积累角速度：

```
Δψ ≈ K(speed) · ∫ u(t) dt      u ∈ {-1, 0, +1}
```

`visor/fastloop/plant.py` 把这个关系建模成 `SteerPlant`：

- `gain_rad_per_s`：参考速度下，每秒按住带来的航向变化
- `speed_exponent`：`K ∝ (speed/ref)^exponent`
- `dead_ms`：小于该时长的按压游戏感知不到
- `max_hold_ms`：单次按压上限

控制器输出的是「按多少毫秒」，不是「左 / 右」。40ms 和 80ms 的差别就是
转向量的分辨率。

## 模块

| 文件 | 作用 |
|---|---|
| `plant.py` | 按住时长 ↔ 航向变化；样本拟合 |
| `controller.py` | 低通 PD + 前馈 + 限幅 + 死区 → `SteerCommand` |
| `actuator.py` | `{key, hold_ms}` 执行契约；独立线程精确按住/松开 |
| `capture.py` | 30fps 采集线程、最新帧槽、帧龄过滤 |
| `loop.py` | 观测 → 控制 → 执行的主循环 |
| `observation.py` | 快环观测契约与回放源 |

## 符号约定

- `lateral_error > 0`：赛道中心在右边 → 向右打。
- `heading_error > 0`：车头需要向右修正。
- `feedforward > 0`：这一拍额外需要的向右角速度（rad/s）。
- `offroad=True`：已出界，快环立刻松键，交给恢复脚本。

## 最小用法

```python
from visor.fastloop import (
    FastLoop, RecordingActuator, ReplayEstimator,
    SteerConfig, SteerController, SteerObservation, SteerPlant,
)

plant = SteerPlant(gain_rad_per_s=1.2)
controller = SteerController(plant, SteerConfig(kp=2.5))
loop = FastLoop(
    ReplayEstimator([SteerObservation(lateral_error=0.3, speed=120)]),
    controller, RecordingActuator(), control_hz=20,
)
loop.run_steps(1)
```

真机：

```python
from visor.config import load_config
from visor.fastloop import ExecutorKeyActuator, build_fast_executor

cfg = load_config("config.yaml")
executor = build_fast_executor(cfg.executor)   # 关掉 ARPG 限速与连按
actuator = ExecutorKeyActuator(executor)
# 然后用 CaptureThread + FrameStateSource 提供观测
```

`build_fast_executor()` 只关掉「刷图执行器」的 25ms 下限和连按；急停、坐标
换算、串口协议都不变。

> **执行器独占**：`build_fast_executor()` 会重新打开串口。快环与刷图服务
> 不要在同一个串口上各开一个进程；赛车时先停掉 `run_server.py`，或者后续把
> 快环接进同一个进程共享执行器。否则会看到「串口被占用」。

## 标定（不需要训练模型）

1. 固定速度跑直线，连续按同一方向键 **20 / 40 / 80 / 160ms**；
2. 每个时长重复 5 次，用光流、消失点或小地图航向读按下前后的航向差；
3. 中速、高速各做一轮；
4. 写入 JSONL：

```json
{"speed": 120, "hold_ms": 40, "yaw_delta": 0.083}
```

拟合：

```bash
python tools/steer_calibrate.py samples.jsonl --ref-speed 120 --out plant.yaml
```

输出 `gain_rad_per_s / ref_speed / speed_exponent / dead_ms / max_hold_ms`，
以及拟合 RMSE 和逐条对比。RMSE 相对平均航向变化超过 ~20% 就先补样本，
不要急着调控制器。

## 不用训练：参考轨示教

赛车最稳的感知不是"分割路面"，而是"认出上次开到哪一段"。这条路不需要
训练模型，只需要录一圈：

```bash
# 1) 真人正常跑一圈，录成视频（OBS / 采集卡都行）
python tools/build_reference_track.py lap.mp4 \
    --out profiles/my_game/fastloop/ref --every 0.25

# 2) 先用截图回放验证（dryrun，不按键）
python run_fastloop.py --ref-dir profiles/my_game/fastloop/ref \
    --replay assets/frames_replay/lap --seconds 20 --log logs/fastloop.jsonl

# 3) 上真机（会真的按键；先停掉 run_server.py，串口独占）
python run_fastloop.py --ref-dir profiles/my_game/fastloop/ref --live
```

原理：

1. 参考轨按时间存一组 keyframe；
2. 运行时 ORB 特征把当前画面匹配到附近 keyframe；
3. `estimateAffinePartial2D` 把 keyframe 的前视点（默认画面中心偏上）映射到当前画面；
4. 前视点相对画面中心的横向偏移就是 `lateral_error`；
5. 连续多帧偏移过大 → `offroad=True`，快环松键，等恢复脚本。

它不依赖路面颜色/纹理，参考帧里已经包含路面、光影和地标。代价是每条赛道、
每种分辨率/视角都要重录。`--start-index` 用于从中途开始。

**特征区域要排掉静止 HUD**：速度表、小地图、技能栏在画面里不动，ORB 会把
它们匹配得非常好，算出来的变换接近单位矩阵，横向误差永远是 0。`--roi`
默认是 `0.05,0.30,0.95,0.95`（去掉顶部 30% 和两边 5%），不同游戏 HUD 位置
不同时改成只剩路面/远景的区域。参考帧和运行时必须用同一个 ROI。

选 keyframe 时不是纯取 inlier 最多的：在"接近最高分"的候选里优先选离当前
进度最近的那个，否则直线段上相邻参考帧几乎一样，keyframe 会来回跳。

## 在线模型怎么参与（不训练）

快环运行时把每一拍的观测和命令写到 JSONL；跑完用报告工具整理成分析包：

```bash
python tools/fastloop_report.py --log logs/fastloop.jsonl \
    --video lap.mp4 --out reports/lap1
```

输出：

- `report.json`：命令率、平均/最大按压时长、盲区与出界窗口；
- `event_*.jpg`：出界、盲区、长时间打满方向的现场截图；
- `prompt.md`：按证据要求模型回答「原因 / 属于感知还是控制 / 可执行的参数或规则」。

在线模型只看这些离线包，不进入 20Hz 控制环。它给出的建议优先落到
`config.yaml` 的 `fastloop.*`、参考轨或恢复规则上。

## 出界恢复

参考轨连续多帧认不出（约 1 秒）或横向误差连续超限，会报 `offroad`，
`OffroadRecovery` 接管：

```
brake（刹车） → reverse（倒车） → steer（向中心修正） → settle（看结果）
  ↳ 还在界外：最多再来 max_cycles 轮
  ↳ 还不行：reset（按重置键）→ 冷却
  ↳ 回到赛道：交还普通控制器
```

配置在 `fastloop.recovery`：

| 字段 | 默认 | 说明 |
|---|---|---|
| `brake_key` | `down` | 刹车键；有些游戏是 `s` |
| `reverse_key` | `s` | 倒车键 |
| `reset_key` | `r` | 重置键；留空表示不按 |
| `brake_ms` / `reverse_ms` / `steer_ms` | 350 / 900 / 500 | 各阶段按住时长 |
| `max_cycles` | 2 | 刹车-倒车-修正最多几轮 |
| `cooldown_s` | 1.5 | 重置后多久允许再次恢复 |

恢复期间普通控制器不接管；每个阶段只按一次键，避免连续重发把键卡住。

## 调参顺序

1. **先标定 plant**：按住 40ms 和 80ms 的航向差必须能分辨。
2. **再调 `kp`**：从 1.5 开始，能在弯里把误差拉回来即可，不要追零。
3. **加 `kd`**：误差开始收敛时压过冲。
4. **开 `slew_rate`**：每拍角速度变化有上限，防止第一帧大误差打满舵。
5. **最后调 `error_lpf`**：感知噪声大就调小（更稳），响应慢就调大。

死区 `deadband` 和最小有效转向 `min_delta_yaw` 是为了不在中心线附近
高频点键；它们不是「精度」参数，调小不会让车更准。

## 控制频率与量化

- 默认 20Hz（50ms 一拍）。30fps 采集、20Hz 控制是合理起点。
- 按压时长被限制在一个控制周期内；高误差时会连续每一拍都按，等效于持续转向。
- 执行器用 `key_down/key_up` 精确计时，不依赖帧对齐；RP2040 固件支持
  这两个 op，且自带 5 秒看门狗。

## 和现有系统的关系

- 慢环（`run_server.py` / FSM）仍然负责局面理解、任务、复盘；
- 快环只负责「这一拍怎么打方向」，不认游戏语义；
- 小地图只做「在哪个赛段 / 航向大概对不对」，不做精确横向定位；
- 在线模型只在离线分析里出现：看录像、解释出界原因、生成赛道脚本初稿，
  不进入 20Hz 控制环。

## 当前进度

已完成：

- 30fps 采集线程与最新帧槽（`capture.py`）
- `{key, hold_ms}` 执行契约，按键时长实测误差 <1ms（`actuator.py`）
- 转向对象模型 + 样本拟合（`plant.py`）
- 低通 PD + 前馈控制器（`controller.py`）
- 主循环、逐拍回调、回放与感知线程
- 参考轨示教（ORB + 仿射）、参考轨构建工具、可执行入口 `run_fastloop.py`
- 出界恢复：刹车 → 倒车 → 修正 → 重置
- `config.yaml` 的 `fastloop:` 段与配置映射
- 44 个快环测试

还没做：

- 赛道脚本 YAML：赛段、地标、预瞄距离、前馈角速度
- 回放评测：同一段录像比较「人类输入 / 控制器输出」

## 已知限制

- **键盘不能同时按油门和转向**：当前 RP2040 固件的 `key_down` 只保留一个键位，
  `key_up` 会松开全部键。游戏如果不会自动加速，需要把固件升级成多键 HID 报告
  （利用键盘报告的 6 个按键槽）或直接做手柄 HID（模拟量转向更理想）。
  本条是上真实赛车游戏前必须确认的。
- **参考轨依赖视角**：分辨率、窗口大小、FOV、UI 布局变化后建议重录。
- **只控制转向**：油门/刹车/道具还没有进入快环；出界恢复里用了刹车和倒车。
- **参考轨是单圈顺序**：倒车或重置后可能丢失当前位置，靠连续失败后的全量重定位
  和恢复脚本兜底。

## 下一步

1. 用真实按键样本跑一次 `steer_calibrate.py`，把默认参数换成标定值。
2. 录一圈参考轨，先 `--replay` 调 `kp/kd`，再 `--live`。
3. 赛道脚本：直线/弯道的前馈与目标速度。
4. 回放评测出界率、转向抖动、圈速方差。
