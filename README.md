# Visor

> **Pure-Vision Embodied Control Engine** · 看得懂画面的通用操作引擎

Visor 让机器像人一样「看屏幕、做判断、动手操作」：目标端只读画面，主机端理解局面，执行器用物理 HID 动作落地。**零进程注入、零内存读取、零游戏协议依赖**——换一款游戏，重做标定即可，不需要改代码。

![Python](https://img.shields.io/badge/Python-3.10--3.13-3776AB?logo=python&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Debian-0A7EA4)
![Vision](https://img.shields.io/badge/Vision-OpenCV-5C3EE8?logo=opencv&logoColor=white)
![Tests](https://img.shields.io/badge/tests-1%2C400%2B-2F855A)
![Local First](https://img.shields.io/badge/local-first-2F855A)

---

## 为什么是 Visor

| | 能力 | 结果 |
|---|---|---|
| **看得见** | 采集卡 / WGC / DXGI 只读画面，OpenCV 毫秒级识别 | 不碰游戏进程，不读内存，不依赖任何游戏接口 |
| **想得快** | 状态机 + 恢复阶梯 + 本地小模型，视觉链路纯 CPU | 端到端 53 ms，1 Hz 决策约占单核 5% |
| **动得准** | 拾取五道闸、场景门 fail-closed、执行器限速与急停 | 宁可不捡，绝不盲按 |
| **教得会** | Profile / 键位方案 / 教程 / 现场教学 / 一句话任务 | 新品类的游戏用标定与知识接入，不改引擎 |

---

## 产品亮点

### 01 · 零侵入感知

采集代理只调用与 OBS、Discord 同一层级的屏幕 API（采集卡 / WGC / DXGI / mss），
把画面编码成 JPEG 经 WebSocket 送到主机。**不注入进程、不读内存、不模拟采集端的任何键鼠输入**。
游戏更新、反作弊升级、客户端换版本，感知链路都不受影响。

### 02 · 毫秒级本地决策

视觉管线常驻主机侧：光柱、A 框、再次挑战按钮、小地图标记、UI 网格都在一帧内完成检测。
720p 到 4K 的单帧检测稳定在 **33–43 ms**，服务端解码 + 检测的端到端预算 **53 ms**。
1 Hz 决策只需约 **5.3% 单核**，J4125 级别的小主机即可长期运行。

默认完全本地，无云依赖；需要更强语义时，可接入 Ollama 或任意 OpenAI 兼容服务。

### 03 · 三级裁决：熟练之后零模型调用

| 层级 | 触发条件 | 决策方式 | 模型调用 |
|---|---|---|---|
| **L0 经验直出** | 局面指纹命中已确认经验 | 直接执行 | **0 次** |
| **L1 本地小模型** | 规则答不上来 | 从系统动作清单中单选 | 1 次 · 本地 |
| **L2 通用大模型** | L1 返回 `others` 或置信度不足 | 生成最多 5 步计划 | 1 次 · 可选云端 |

经验不会「记一次就生效」：候选经验要经过 **实测对账** 两次有效才晋升，再失败两次即淘汰。
模型只负责「做什么」，**不许指路**（参数中出现坐标一律拒绝），也永远不会绕过视觉证据。

### 04 · 五道闸：绝不盲按

拾取键只在证据链完整时才会落下：

1. **场景门**——必须是战斗界面；未标定画面默认拦下（fail-closed）。
2. **A 框结构**——暗底 + 白色字形双判据，拒绝伤害数字与技能图标。
3. **邻近目标**——A 框必须贴近当前目标，且目标仍然存在。
4. **停步再按**——先停步，只认停步之后的帧。
5. **帧时效**——按键所用画面超过 400 ms 即放弃，等下一帧。

任何绕过都会计入 `blind_tap_violations`，该计数必须恒为 0。急停 `panic` 永远放行，
执行器在途命令立即取消并优先发送松开指令；RP2040 固件另有 5 秒看门狗，主机失联时自行释放所有按键。

### 05 · 自主恢复：卡住也能自己出来

进度看门狗把局面分为 `frozen / idle / stalled / gated / loading` 五类，按级别进入恢复阶梯：

```
重定位 → 四向探路 → ESC 关弹窗 → 脱困键 → 重新聚焦
  → 八向脱困 → 重开本局 → 视觉模型看画面 → 文本模型换策略 → 新一轮
```

由轻到重、每级 8 秒升级，动作之间有限速，最多等待 60 秒一轮，不停止尝试
（`max_cycles: 0` 即无限）。恢复动作同样受铁律约束——**恢复永远不会按拾取键**。

### 06 · 可教的知识层：换游戏不改代码

引擎不区分游戏，区分游戏的是 `profiles/<id>/`：

- `profile.yaml`：区域、阈值、该游戏的配置覆盖
- `scheme.yaml`：走位、主攻、技能、拾取、交互、返回的物理键位
- `templates/`、`labels.json`：场景锚点、反例模板、人工标答台账
- `lessons/`、`agent/`：图文教程编译出的判据与「什么时候按」的知识

同一套引擎可以跑点地面 ARPG、WASD MMO，也能跑网页游戏与 Windows 桌面任务。
**动词的证据写死，知识改不掉**——YAML 可以让它少做，不能让它在没有 A 框时按拾取键。

### 07 · 拟人运动学（可选）

轨迹不是「随机弯一下」，而是按人的运动学不变量生成：Fitts 律定总时长、亚运动分段、
2/3 幂律让急弯减速、噪声强度随速度增长、落点符合二维高斯。节奏层用双态 Markov + 1/f
长程相关 + 对数正态，连按具备重尾簇长与「越按越快」的结构。

这一层用于降低纯统计模型判定的短期风险，**不是安全方案**；关闭后完全退化到确定性行为。

### 08 · 产品级运维

- **原子写**：状态文件走「临时文件 → fsync → rename → 目录 fsync」，断电不留半截文件。
- **升级可回退**：整包解到 `releases/<version>/`，新引擎先自检、再切指针，失败原地不动。
- **健康监控**：上线后按真实负载检测卡住 / 变慢 / 烧模型 / 空转，连续 3 个坏窗口自动回滚。
- **可观测**：实时标注画面、事件流、JSONL 审计日志；Bark / 企业微信 / 钉钉 / Slack / SMTP 告警。

---

## 与传统脚本的差别

| | 传统宏 / 脚本 | Visor |
|---|---|---|
| 感知方式 | 固定坐标、内存读取、进程注入 | 纯画面视觉，零侵入 |
| 换游戏 | 重写脚本 | 标定 profile + 键位方案 |
| 决策 | 固定循环 | 视觉证据 + 状态机 + 模型兜底 |
| 卡住 | 原地空转 | 看门狗 + 分级恢复 |
| 安全 | 到点就按 | 五道闸 + 急停 + 固件看门狗 |
| 经验 | 人改脚本 | 对账后晋升，可回滚 |
| 部署 | 绑死一台机器 | 采集 / 决策 / 执行可分离 |

---

## 架构

```mermaid
flowchart LR
  subgraph PC["游戏 PC · Windows"]
    A["采集代理<br/>dxcam / mss / 采集卡"]
  end
  subgraph HOST["局域网主机 · J4125 / RPi5"]
    V["视觉管线<br/>OpenCV"]
    D["决策内核<br/>FSM · 自愈 · 三级裁决"]
    M["本地小模型<br/>可选"]
    O["仪表盘 · 告警 · 审计"]
  end
  subgraph ACT["物理执行器"]
    H1["RP2040 USB HID"]
    H2["RPi5 USB Gadget"]
    H3["PCA9685 舵机"]
  end
  A -- "JPEG / WebSocket · 只读画面" --> V
  V --> D
  M -. "建议 / 裁决" .-> D
  D --> O
  D -- "HID 报文" --> ACT
```

采集、决策、执行三段解耦：换采集端不影响策略，换执行器不影响视觉，
换游戏只换 profile。控制面与数据面分开，升级与回退互不污染。

---

## 性能

数据由 `scripts/benchmark.py` 用 `config.yaml` 的部署配置生成（含模板匹配与场景门）：

| 测项 | 数值 |
|---|---|
| 单帧检测 @ 720p / 1080p / 1440p / 2160p | 32.6 / 41.6 / 41.8 / 43.3 ms |
| JPEG 编码 @ 1440p（代理侧） | ~10 ms |
| JPEG 解码 @ 1440p（服务端） | ~12 ms |
| **端到端单帧预算** | **53 ms** |
| 1 Hz 决策 CPU 占用 | ≈ 5.3% 单核 |
| 内存（100 帧处理） | 6.7 MB 驻留 / 16.6 MB 峰值 |
| 带宽 @ 1440p q80 · 2 fps | ~234 KB/s |
| 真实屏幕检测（2560×1440） | 中位 37 ms / p95 42 ms |

复现：

```bash
python scripts/benchmark.py
```

ARM 板卡与自定义截图集：

```bash
python scripts/benchmark.py --replay-fps 5 8 10 --runs 120 --profile tli_phone960
python scripts/benchmark.py --samples-dir "<截图目录>" --profile "<游戏配置>"
```

---

## 安装

### 环境要求

- Windows 10/11，或 Debian / Ubuntu（J4125、RPi5、RK3566 等均可）
- Python **3.10 – 3.13**
- 可选：采集卡、RP2040 开发板、RPi5 USB Gadget、PCA9685 舵机、Ollama

### Windows

```powershell
git clone https://github.com/GameSheep/visor.git
cd visor
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt

# 可选：高性能采集与 OCR
.venv\Scripts\pip install dxcam
.venv\Scripts\pip install pytesseract rapidfuzz
```

### Linux

```bash
git clone https://github.com/GameSheep/visor.git
cd visor
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 安装自检

```bash
# 只查配置与文件，不碰硬件
python -m visor.preflight --offline

# 完整检查：包含串口探活与采集试抓
python -m visor.preflight
```

自检结论分三档：`ok`（会动手且对得上）、`dry`（链路通但不会真的输入）、
`blocked`（存在硬伤）。**`dry` 不是通过**——它意味着现在只是「看起来在跑」。

---

## 五分钟跑通（无需游戏）

```bash
# 终端 1：内置模拟器 + 完整刷图闭环
python run_server.py --sim

# 浏览器打开
http://127.0.0.1:8765/
```

仪表盘提供实时标注画面、FSM 状态、拾取 / 刷图 / 导航统计、事件流，以及 ▶ ⏸ ⛔ ♻ 控制。
右边「自主恢复」面板可以看到卡在哪一级、恢复到了哪一步、模型给了什么建议。

卡壳自愈演示：

```bash
python tools/stuck_demo.py
```

---

## 四种开箱形态

### 网页游戏：一个快捷键开始

Windows 下双击 `start_webgame.cmd`，按 **F8** 开始、**F9** 急停。
后台助手直接复用视觉、决策与本地模型，无需另起采集代理或服务端。

```bat
start_webgame.cmd                :: 前台日志
start_webgame.cmd --background   :: 静默后台
start_webgame.cmd --stop         :: 完全退出
start_webgame.cmd --profile jiumeng_web
```

遇到陌生按钮可以先按 F8 进入按钮教学，再把鼠标放在按钮中心按 F7：
程序记录局部图像与位置，连续两帧确认后点击一次。
教过的按钮按页面标题保存在本机 `webgame-buttons/`。

### Windows 桌面任务：对话式委托

```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_desktop.ps1
start_desktop.cmd
```

文字或语音下达任务，例如「把面板上的两个样品编号摘下来放到 Notepad++」。
助手会读取前台窗口、规划步骤、逐条验收，并把结果写入独立文本文件。
F9 随时停止；失败会说明缺哪一条验收条件，而不是假装完成。

### 游戏刷本：完整闭环

```bash
python run_server.py --sim              # 模拟器联调
python run_server.py --profile tli_phone960   # 真机 profile
```

拾取 → 拾满 / 通关 → 结算页「再次挑战」→ 下一张图，无需人工介入。

### 赛车 / 连续控制：参考轨示教（实验）

赛车是 30fps 采集 + 20Hz 连续转向，不是 1Hz 的离散决策。快环不训练模型，
而是把一段真人跑图录像当作参考轨：

```bash
# 录像 → 参考轨（keyframe 序列）
python tools/build_reference_track.py lap.mp4 --out profiles/my_game/fastloop/ref

# 先回放验证，不按键
python run_fastloop.py --ref-dir profiles/my_game/fastloop/ref \
    --replay lap.mp4 --seconds 20 --log logs/fastloop.jsonl

# 上真机（会按键；快环独占串口）
python run_fastloop.py --ref-dir profiles/my_game/fastloop/ref --live
```

运行时用 ORB 把当前画面匹配到附近 keyframe，仿射变换给出横向误差；
控制器输出的是 `{key, hold_ms}`，按压时长由标定过的转向模型换算。
出界后自动执行刹车 → 倒车 → 修正 → 重置。详见
[docs/fastloop.md](docs/fastloop.md)。

---

## 部署

### 方案 A · 单机（游戏 PC）

最小链路：一台 Windows PC 同时运行采集、决策与执行（默认 `dryrun`，零真实输入）。
适合联调、网页游戏与桌面任务。

### 方案 B · 分布式（推荐）

```
游戏 PC（Windows）                         局域网主机（J4125 / RPi5）
采集代理 ── JPEG / WebSocket · token ──►  服务端：视觉 + 决策 + 仪表盘
                                                    │
                                                    ▼
                                            物理执行器（USB HID / 串口）
```

**1）主机侧一键部署（Debian / Ubuntu）**

```bash
bash scripts/install_j4125.sh     # 系统依赖 + venv + tesseract + systemd 自启
systemctl status visor
cat .token                        # 自动生成的访问令牌
```

**2）游戏 PC 采集代理**

```bash
.venv/Scripts/python run_agent.py \
    --server http://192.168.1.20:8765 \
    --token <服务端 token> \
    --fps 2
```

代理只读屏幕画面，不注入进程、不读内存、不模拟任何键鼠输入。

**3）打包为单文件代理（可选）**

```bat
scripts\build_agent_exe.bat
dist\visor-agent.exe --server http://<主机 IP>:8765 --token <token>
```

单文件、零安装；打包配置已排除所有按键模拟库。

### 执行器

| 后端 | 适用场景 | 说明 |
|---|---|---|
| `dryrun` | 联调 / 测试 | 只记录日志，零真实输出 |
| `rp2040` | 通用 USB HID | 刷入 `firmware/rp2040/`，键盘 + 16 bit 绝对鼠标 |
| `rpi5_hidg` | RPi5 直连 | USB-C 数据线连接，`sudo bash scripts/setup_rpi5_hidg.sh` |
| `pca9685` | 机械按压 | PCA9685 + 舵机，仅按键，配 `approach_mode=keys` |

### 标定

视觉阈值必须来自**真实游戏画面**，不能照搬模拟器或别的游戏：

```bash
# ① 抓一张带目标的画面
python tools/grab_frame.py --out shot.png

# ② 采样光柱 HSV，把输出写进 config.yaml
python tools/calibrate_hsv.py --image shot.png --rect 600,300,80,160 --name gold

# ③ 裁 A 框模板（换版本或分辨率后需重裁）
python tools/auto_template.py --image shot.png --kind aframe --rect 845,447,20,20
```

场景门、反例模板与回放分类的完整流程见 [profiles/README.md](profiles/README.md)。

### 升级与回滚

```bash
# 开发机：打包
python tools/release.py                    # → dist/visor-0.2.0.tar.gz

# 设备首次采用「可升级布局」（包 + 受信发布渠道的 SHA-256）
sudo deploy/install.sh dist/visor-0.2.0.tar.gz <sha256>

# 之后每次升级：校验 → 自检 → 切指针（失败原地不动）
sudo visor-install visor-0.2.1.tar.gz
sudo systemctl restart visor
```

可升级布局把引擎装在 `/opt/visor`、数据放在 `/var/lib/visor`，
升级不碰用户的截图、台账与经验。
版本三元组（引擎 / 数据布局 / 配方 DSL）不匹配时拒绝启动或升级。

---

## 教它玩一款新游戏

### 1）键位方案

```bash
python tools/learn_input.py --profile my_game --preset tli_pc --ask
python tools/learn_input.py --profile my_game --print
```

不知道的能力标为 `unknown`，程序**不按**；致死冲突（例如 `WASD` 与拾取键同键）拒绝加载。

### 2）教程与判据

在 `profiles/<id>/lessons/<游戏>.md` 里写界面、物体、流程、键位、禁忌，
然后编译成可核对的判据：

```bash
python tools/teach.py --profile my_game
python tools/teach.py --profile my_game --check
```

### 3）一句话开跑

```bash
curl -X POST http://127.0.0.1:8765/api/command \
     -H "X-Token: $TOKEN" \
     -d '{"text":"刷三局K7，只捡金色，第三局打完就停"}'
```

局数、拾取颜色、停止条件都会落到执行，而不是「听懂一半却显示匹配成功」。

### 4）现场教学

「刚才那个是宝箱，走近后出现交互提示再按 E」——程序回查关键帧，把话拆成
**见到什么 / 何时动手 / 做什么 / 怎样算成功**。规则先以 `pending` 试一次，
看到约定成功标志才升为 `verified`；改规则升版本，撤销回到上一版。

---

## 安全设计

- 非回环的 WebSocket / REST 入口强制 token，常数时间比较；无 token 连接直接拒绝。
  仅绑定回环时默认免鉴权，可用 `server.require_token` 打开。
- 帧只走局域网，默认无云依赖；`.token` 以隐藏属性 / `600` 权限保存。
- systemd 单元启用 `ProtectSystem`（`full` / `strict`）与 `NoNewPrivileges`。
- 执行安全四层：token → FSM 铁律 → 限速 + 急停 → 模型建议白名单。
- 固件看门狗：主机失联 5 秒后自动释放所有按键，并返回 `watchdog_release` 回执。
- JSONL 审计：每次决策、按键、点击、拦截都可事后追溯。

---

## 可观测与运维

| 能力 | 入口 |
|---|---|
| 实时仪表盘 | `http://<主机>:8765/` |
| 配置 / 标定 / 试跑 / 告警 | `http://<主机>:8765/settings` |
| 图片审查（图上步骤下） | `http://<主机>:8765/review` |
| 自主恢复状态 | `GET /api/autonomy` |
| 健康与回滚明细 | `GET /api/health` |
| 事件审计 | `logs/events.jsonl`（5 MB 滚动） |
| 模型裁决记录 | `logs/arbiter.jsonl`、`logs/supervisor.jsonl` |

告警默认推荐 **Bark（iOS）**：填 key、发测试、立即收到；也支持通用 Webhook、
企业微信、钉钉、Slack 与 SMTP。`blind_taps` 一旦非 0 会立即告警。

配置分两层：`config.yaml` 手写并保留注释，页面修改只写入 `config.runtime.yaml`，
删除即可回滚。所有修改原地生效，非法项整批拒绝并给出字段路径。

---

## 测试与质量

```bash
python -m pytest tests/ -q                      # 全量回归
python -m pytest tests/ -q --cov-fail-under=78  # 与 CI 相同的覆盖率门槛
```

覆盖端到端刷图闭环、真实帧回归、A 框精度、自主恢复、模型预算熔断、
监督层权力边界、固件协议字节级一致性、配置热更新与 fuzz 加固。
CI 在 Python 3.11 / 3.13 上运行测试与 preflight。

---

## 项目结构

```
visor/
├── vision/          # 光柱 / A 框 / 再次挑战 / 小地图 / UI 网格
├── decision/        # FSM / 恢复 / 仲裁 / 监督 / 配方
├── executor/        # dryrun / rp2040 / rpi5_hidg / pca9685
├── server/          # FastAPI：WS 上行、REST 控制、仪表盘、告警
├── agent/           # dxcam / mss 采集 + WebSocket 客户端
├── assistant/       # 对话助手、本地意图、语音
├── sim/             # 合成 ARPG 世界（离线联调）
├── fastloop/        # 30fps 连续控制：参考轨定位 / PD / 按压时长 / 出界恢复
├── humanize.py      # 疲劳 / 走神 / 偏好
├── motion.py        # Fitts 轨迹 / 节奏
├── atomic.py        # 原子写 + 跨进程锁
└── monitor.py       # 上线后体检与回滚
firmware/rp2040/     # 组合 HID 固件
profiles/            # 按游戏组织的标定、键位、教程与知识
tools/               # 自检 / 标定 / 回放 / 压测 / 发布
deploy/              # systemd 单元、安装器、升级布局
web/                 # 仪表盘、设置页、审查页
tests/               # 1,400+ 自动化用例
```

---

## 文档

| 文档 | 内容 |
|---|---|
| [docs/操作方案.md](docs/操作方案.md) | 键位方案与冲突规则 |
| [docs/游戏者.md](docs/游戏者.md) | 目标 / 技能 / 判据 / 动词的分层 |
| [docs/小地图与词表.md](docs/小地图与词表.md) | 定位与掉落名词表 |
| [docs/游戏术语与参考图.md](docs/游戏术语与参考图.md) | 术语、判据与标答规范 |
| [docs/fastloop.md](docs/fastloop.md) | 快环：30fps 连续控制、按压时长标定 |
| [docs/升级引擎.md](docs/升级引擎.md) | 升级布局、版本号与回退 |
| [docs/完成度审查.md](docs/完成度审查.md) | 已验证范围与剩余缺口 |
| [profiles/README.md](profiles/README.md) | 新游戏接入手册 |

---

## 风险提示

游戏自动化可能违反目标游戏的服务条款，导致账号受限。请在单机 / 测试环境或自有服务器上验证，
自行承担使用风险。本项目不包含内存读写、进程注入或反检测对抗模块；拟人化层仅降低统计特征，
不构成任何形式的封号风险豁免。
