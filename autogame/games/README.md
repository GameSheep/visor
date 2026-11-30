# 游戏适配与经验目录

共享层提供按键期限、观测稳定性、风险信号复核和路线几何。`AsyncGameEnv` 和游戏适配器使用同一套观测稳定性判断。适配器负责把自身画面、输入绑定和目标状态转换成运行时能用的信号。

```text
autogame/games/
  control.py                  按键期限、信号稳定性、风险复核
  navigation.py               路线拟合、位置投影和弯道测量
  artifacts.py                游戏与场景目录、旧经验导入
  supertuxkart/                SuperTuxKart 路线格式、视觉与驾驶

<knowledge-root>/games/supertuxkart/
  geometry_policy.npz          游戏共享的路面几何策略
  conditioned_reflexes.json    游戏条件反射
  tracks/<track-id>/
    learned_sectors.json       赛道路段经验
    local_road_policy.npz      赛道策略
    champion.json              赛道冠军参数
    experience/                赛道复盘
    debug/                     事故和完赛画面
```

SuperTuxKart 从路线校准稳定、无出界、无复位的完赛轮更新游戏共享策略。共享输入使用相对车头的道路几何和速度，去掉圈内位置。新赛道在缺少可靠路线时可以读取共享策略，由当前画面复核转向。特定赛道的弯道偏置留在该赛道目录中。

新游戏可以沿用共享控制和存储能力。通过 `GamePlugin` 提供自己的状态提取、语义动作和奖励判断。跨游戏验证要用各自可观察的目标结果，例如赛车完赛、房间切换或目标计数变化。

旧赛道经验在首次运行对应赛道时自动导入。原启动脚本和 `python -m autogame.stk_driver` 入口继续可用。
