# 评估项目完成度与玩法方向

> 看看我这个项目，有没有搞头，我想要将来我把一些有些玩法直接和 程序说，程序就能按照我描述的方法开始进行游戏就行了，操作非常简单， 复杂的事全部放在程序这里， 你看看我的完成度

<details><summary>4 previous messages</summary>

> 我会按你想要的使用方式来评估：玩家说一句玩法，程序理解目标、开始操作，再根据游戏画面决定下一步。我先看项目里这条流程已经接通了哪些环节。
>
> <details><summary>Ran 15 commands</summary>
>
> - Ran `rg --files -g '!node_modules' -g '!dist' -g '!vendor' | Select-Object -First 200`
> - Ran `git status --short --branch`
> - Ran `Get-ChildItem -Force | Select-Object Name,Mode`
> - Ran `Get-Content -Encoding utf8 autogame/agent/goals.py -TotalCount 220`
> - Ran `rg -n 'goal|assistant|recipe|自然语言|玩法' web/settings.html web/dashboard.html autogame/server run_agent.py | Select-Object -Last 115`
> - Ran `Get-Content pytest.ini; Get-ChildItem profiles -Directory -Name; Get-ChildItem logs -Name | Select-Object -Last 35; Get-Content -Encoding utf8 tests/test_assistant.py -TotalCount 100`
> - Ran `Get-Content -Encoding utf8 docs/完成度审查.md -TotalCount 65`
> - Ran `rg --files profiles/tli_phone960; rg -n 'goal|skill|teach|patch|ALLOWED|action|提案' autogame/assistant/brain.py autogame/assistant/dialog.py | Select-Object -First 85`
> - Ran `.\.venv\Scripts\python.exe -m pytest -q -o addopts= tests/test_assistant.py tests/test_agent.py tests/test_e2e.py`
> - Ran `Get-Content -Encoding utf8 docs/游戏者.md -TotalCount 90; Get-Content -Encoding utf8 profiles/tli_phone960/goals.yaml; rg -n 'agent|dryrun|profile|enabled:' config.yaml | Select-Object -First 60; rg --files autogame/assistant`
> - Ran `.\.venv\Scripts\python.exe tools/agent_play.py --profile tli_phone960 --check`
> - Ran `(Get-Content -Encoding utf8 autogame/assistant/brain.py)[484..505]; rg -n 'GroupRunner|group_runner|run_group|compile_group|parse_command' autogame | Select-Object -First 85`
> - Ran `Get-Content -Encoding utf8 'profiles/tli_phone960/groups/刷k7.yaml','profiles/tli_phone960/groups/刷一局.yaml'; rg -n '^class |^def |def ' autogame/groups.py | Select-Object -Last 85; rg -n 'group|compile|command' autogame/server/app.py | Select-Object -Last 70`
> - Ran `(Get-Content -Encoding utf8 autogame/server/app.py)[623..660]; (Get-Content -Encoding utf8 autogame/groups.py)[278..306]; (Get-Content -Encoding utf8 autogame/groups.py)[985..1017]; (Get-Content -Encoding utf8 autogame/groups.py)[565..580]; Get-Content -Encoding utf8 profiles/tli_phone960/agent/cues.yaml -TotalCount 18; git status --short`
> - Ran `$env:PYTHONIOENCODING='utf-8'
> @'
> from pathlib import Path
> from types import SimpleNamespace
> import autogame.groups as g
> p=SimpleNamespace(root=Path("profiles/tli_phone960"))
> w=g.load_world(p)
> for group in g.load_groups(p):
>  print(group.name,group.gaps(w,p.root/"templates"))
> for phrase in ("搬砖","再来一局","刷三局 K7，只捡金色掉落，第三局结束就停"):
>  r=g.route(phrase,g.load_groups(p),w)
>  print(phrase,r.to_dict())
> '@ | .\.venv\Scripts\python.exe -`
>
> </details>
>
> 我拿“刷三局 K7，只捡金色掉落，第三局结束就停”试了项目里的指令匹配。它认出了 K7，但返回的仍是原来的刷图流程，没有带上局数和拾取条件。这个例子能看出，离你想要的体验具体还差在哪里。
>
> <details><summary>Ran 3 commands</summary>
>
> - Ran `rg -n '^def test|^async def test|sleep|timeout' tests/test_e2e.py; (Get-Content -Encoding utf8 autogame/groups.py)[1051..1069]; git status --short`
> - Ran `(Get-Content -Encoding utf8 tests/test_e2e.py)[229..263]; rg -n 'ask|route|command' web/settings.html | Select-Object -Last 38; rg -n '^def test' tests/test_groups.py | Select-Object -Last 12`
> - Ran `(Get-Content -Encoding utf8 autogame/groups.py)[841..866]; .\.venv\Scripts\python.exe -m pytest -q -o addopts= tests/test_groups.py`
>
> </details>
</details>

**有搞头，值得继续做。按你说的目标——“我用自己的话讲玩法，程序就照着玩”——我会把当前产品完成度粗估在四成左右。** 这是按玩家实际能做成什么来估的。你已经有一套能看画面、做动作、根据结果继续玩的引擎。现在最大的缺口，是玩家一句话里加的条件，程序能不能逐条听懂、执行，并且知道什么时候该停。

我拿你仓库里现成的《火炬之光：无限》配置，直接试了三句话：

| 我说的话 | 程序现在的实际表现 |
|---|---|
| “搬砖” | 准确匹配到“刷 K7”。启动前检查发现，第一步要点的 K7 节点还缺识别模板。它知道你想干什么，也能指出卡在哪里。 |
| “再来一局” | 准确匹配到“刷一局”，通过了静态启动检查。但这份流程在结算后会点“再次挑战”并循环。如果我的意思是只玩一局，它会多玩。 |
| “刷三局 K7，只捡金色掉落，第三局结束就停” | 指令匹配器因为句子里有“K7”，仍然选中了原来的刷 K7 流程。返回的任务没有带上“三局”“只捡金色”和“结束就停”。 |

第三句最能说明你现在的位置。**玩家说十种不同的话来启动同一个玩法，你已经做到了；玩家改一句话，让程序这次换一种玩法，仍然是主要缺口。** 而且这个问题比“听不懂”更影响体验，因为匹配成功后，玩家有理由相信整句话都生效了。[指令匹配实现](./autogame/groups.py:771) · [刷一局流程](./profiles/tli_phone960/groups/刷一局.yaml) · [刷 K7 流程](./profiles/tli_phone960/groups/刷k7.yaml)

**底层值得保留。** 我实际跑了对话助手、游戏者、指令组和端到端四组测试，合计 **161 个通过**。其中一个端到端测试要求程序在模拟游戏里完成一轮刷图、点击“再次挑战”、进入下一张图继续拾取，并且全程没有盲按拾取键。这个结果说明，你已经打通了从画面到操作、再从操作结果决定下一步的链路。本次验证覆盖模拟环境，真实游戏里能连续稳定跑多少局，仍然未知。[端到端测试](./tests/test_e2e.py:211)

还有一个很值得先修的细节，直接关系到你想要的“操作简单”。现在同样一句“刷 K7”，**专门的指令入口**会先查缺不缺模板，引擎暂停时也会恢复；**对话助手入口**匹配到组名就挂上任务、回复“开始跑”，少了前面这两步。对玩家来说，从哪个框说同一句话，结果都应该一样。把两个入口接到同一套启动逻辑，是一项很小、但能立刻改善体验的改动。[指令入口](./autogame/server/app.py:625) · [对话助手入口](./autogame/assistant/brain.py:487)

**我建议把下一版的验收目标定得很具体：让一个没看过配置的人，在真实游戏里说“刷三局 K7，只捡金色，打完停”，然后可以把手拿开。** 为了做到这件事，程序需要自己记住地图、局数、拾取条件和停止条件；缺 K7 的识别素材时，只请玩家在当前画面上点一次；每次看到结算才计一局，第三次结算就停。哪一条暂时做不到，就在动手前把那一条说清楚。

做到这一步，你就有了一个别人上手几分钟便能判断价值的产品。后面加第二种玩法时，最有意义的衡量标准是：**玩家还需要你改多少代码、填多少配置，才能让那句话生效。**

> 你准备一下，看看还有什么需要开发的东西，尽量写的详细一点

<details><summary>2 previous messages</summary>

> 我会沿着“说出玩法 → 开始执行 → 按要求结束”再核对一遍代码，把待开发项写成清单。每项都会说明可以复用什么、还缺什么，以及做完后怎样验收。
>
> <details><summary>Ran 6 commands</summary>
>
> - Ran `rg --files autogame | Sort-Object`
> - Ran `rg -n '教|纠正|标定|口令|指令组|试跑|条件|素材' web/settings.html | Select-Object -First 75; rg -n 'class |def ' autogame/teach.py | Select-Object -First 54`
> - Ran `Get-Content -Encoding utf8 profiles/tli_phone960/agent/skills.yaml,profiles/tli_phone960/scheme.yaml | Select-Object -First 150; (Get-Content -Encoding utf8 autogame/groups.py)[897..987]`
> - Ran `Get-Location; git status -sb; Get-ChildItem docs -Name; rg --files -g 'AGENTS.md'`
> - Ran `rg -n 'ui_task|on_scene|agent_runner' autogame/server/hub.py | Select-Object -Last 47; rg -n 'color|gold|金色|白色' profiles/tli_phone960/profile.yaml | Select-Object -First 25; (Get-Content -Encoding utf8 autogame/groups.py)[1073..1103]`
> - Ran `rg -n 'class (Pillar|Target|SceneState)|rarity|priority|color|颜色' autogame/protocol.py autogame/decision/fsm.py autogame/agent/verbs.py | Select-Object -First 62`
>
> </details>
</details>

我建议把下一版定成一个很具体的产品：**先让一个没读过项目文档的人，打开《火炬之光：无限》，说“刷三局 K7，只捡金色，第三局打完就停”，然后把手从鼠标上拿开。** 程序能做就开始，缺哪项就当场引导他补哪项，结束后说清实际完成了几局。

选这句话有个好处：它同时考验程序能否听懂地图、局数、拾取偏好和停止条件，也能暴露视觉识别、动作执行和任务管理的问题。做通以后，把“三局”换成“两局”、把“只捡金色”换成“都捡”，应当自然生效。**这才是你想要的产品开始成立的标志。**

## 一、现有项目里，哪些东西可以直接用

| 已有能力 | 能帮你省下什么开发 |
|---|---|
| 截图、场景识别、掉落检测、键鼠执行 | 已经有从画面到操作的通路，可以在其上补任务约束。 |
| 走位、战斗、拾取、脱困、再次挑战 | 新玩法可以调用现有动作。模拟端到端测试已经覆盖刷完一轮、进入下一张图并继续拾取。 |
| 指令组、游戏手册、术语和别名 | “搬砖”“刷图”可以指向已教的玩法。已有知识能作为理解新句子的基础。 |
| 对话、语音入口、暂停、急停和撤销 | 用户入口已有基础，开发重点是让不同入口遵守同一份任务要求。 |
| 截图教学、模板裁剪、回放和事件日志 | 缺素材时，可以把现有工具串成一次简短的教学交互；失败后也有基础可查。 |

上一轮实际跑过的四组测试合计 **161 个通过**。这次继续核对了指令执行、游戏配置、拾取选择和任务结束后的调度。下面的真机验收均是**待完成的目标**。尤其要注意，现有示例配置注明视觉素材来自手机录屏，操作方案使用 PC 键鼠；最终必须在你实际玩的客户端和分辨率上验证。[端到端测试](./tests/test_e2e.py:211) · [现有操作方案](./profiles/tli_phone960/scheme.yaml)

## 二、第一版必须开发的六件事

### 1. 让一句话变成一份有约束的任务

现在直接匹配“刷三局 K7，只捡金色，第三局结束就停”，匹配器会因为出现了“K7”而选中“刷 K7”。匹配结果里没有局数、拾取限制和停机条件。**这是优先级最高的问题，因为系统可能把只听懂一部分的话显示成匹配成功。** [现有指令匹配](./autogame/groups.py:771)

建议先支持下面这些玩家真正会说的表达：

| 玩家说的话 | 程序需要保留下来的意思 |
|---|---|
| “去 K7 刷三把” | 地图 K7；目标为完成三局。 |
| “金色才捡，其他跳过” | 本次任务只允许拾取识别为金色的目标。 |
| “金色优先，其他也捡” | 金色排序靠前，其他目标仍然允许拾取。 |
| “打完这把就停” | 修改当前任务，在本局结算时停止。 |
| “现在停” | 立即停止当前动作和后续调度。 |
| “照上次那套，再刷两把” | 复用上次的地图和拾取条件，本次局数改为二。 |

实现时，先把**玩法、地图、完成几局、拾取条件、何时停止**保存为本次任务的数据，再让执行器读取。现有别名匹配可以继续用来找“刷 K7”这个基础玩法。每个附加条件都要有去向；遇到“只捡值钱的”这种尚无定义的要求，程序应只问一句“你这里说的值钱，是指金色掉落吗？”已经明确的地图和局数应保留。

**验收**：用“三把、三局、三次”等不同表达得到同一任务；“只捡”和“优先捡”产生不同的执行结果；加入一个当前做不到的要求时，系统能指出具体哪一条，绝不悄悄按默认玩法开跑。

### 2. 合并启动入口，保证程序说“开始”时真的能开始

现在专门的指令入口会检查缺失模板、识别急停状态，并在允许时恢复暂停的引擎；对话助手的启动路径则是在匹配组名后直接挂上任务、回复“开始跑”。同一句话从两个入口进入，玩家可能得到不同结果。[指令入口](./autogame/server/app.py:605) · [对话入口](./autogame/assistant/brain.py:487)

建议让打字、语音和页面按钮都走同一个启动函数。它负责判断当前能否取得新画面、游戏和操作方案是否匹配、这次任务需要的识别能力是否齐备，以及当前有没有另一项任务。用户只需要看到三个结果：

- **已经开始**：“开始刷 K7，共三局，只捡金色，第三局结算后停。”
- **需要教一次**：“我还认不出 K7。请在这张星图上点一下 K7。”
- **需要处理现场**：“当前处于急停状态，任务尚未开始。”

另外，同一句语音因网络重试提交两次，应仍然只有一份任务。已有任务时，“再加两局”和“换成另一张图”也要有各自明确的行为。

**验收**：同一句话从三个入口发起，得到相同的任务和启动结果；缺 K7 模板时三个入口都能说清原因；重复提交不会把进行到第二局的任务重置为第一局。

### 3. 把“完成几局”和“停下来”做成真正的执行能力

现有“刷一局”流程在结算后点击“再次挑战”，然后跳回第一步。指令组结束后，主循环又可以回到默认游戏逻辑。这里有两个独立的问题：**一局怎么算完成，以及用户要求停止后谁还可以继续操作。** [现有刷一局配置](./profiles/tli_phone960/groups/刷一局.yaml) · [任务结束后的调度](./autogame/server/hub.py:540)

建议为每次任务记录当前地图、已完成局数、本局是否已计数、当前步骤和结束原因。用游戏画面确认“进入本局 → 战斗 → 本局结算”，只在本局首次确认结算时加一。达到目标局数后，应在点击“再次挑战”**之前**结束，并让程序保持停止，直到用户发来新指令。

这部分有四个尤其值得写进测试的场景：

- 结算画面停留十秒，连续识别几十帧，完成数只加一。
- 启动时人物已经站在上一局的结算页，旧结算不能算进这次任务。
- 第二局断线后重连，界面仍是结算页，不重复计数；现场无法确认时显示“待确认”。
- 用户说“打完这把停”后，允许当前战斗完成；用户说“现在停”后，不再发出下一条游戏操作。

**验收**：让模拟器跑三局，日志里有三次独立结算，第三次结算后没有第四次进图、拾取或自由走位。这个场景也要在真机复验。

### 4. 让拾取条件一路生效到最后一次按键

当前掉落对象已经有颜色字段，现有决策会结合距离、颜色等因素选目标。这是很好的基础。但“金色优先”和“只捡金色”含义不同：前者可以排序，后者需要在整个任务中排除不合条件的目标。[掉落数据](./autogame/protocol.py:109) · [现有目标选择](./autogame/decision/fsm.py:925)

要补的地方包括：

- **选目标前过滤**。画面只有粉色掉落时，继续执行其他步骤。
- **按键前复核**。走向金色的途中，目标可能消失，旁边也可能出现其他掉落。
- **验证游戏实际捡到什么**。如果游戏的拾取键会自动选择附近物品，两种颜色挤在一起时，仅靠光柱颜色可能无法保证结果。这需要用真实游戏验证。能区分时执行，分不清时跳过或报告。
- **限定作用范围**。“这次只捡金色”随本次任务结束；只有用户说“以后都这样”才保存成默认偏好。

**验收**：分别准备“只有金色、只有粉色、两者相邻、途中目标消失”四类场景。测试既看程序选了谁，也看它最终有没有按拾取，以及实际拾取结果能否核实。

### 5. 把缺素材变成玩家只需点一下的教学流程

现在“刷 K7”已经能明确指出第一步缺 K7 模板。最有价值的改进，是把这个诊断直接接到解决问题的动作上。仓库里已经有截图、裁剪、教学材料和模板检查，可以复用。[刷 K7 配置](./profiles/tli_phone960/groups/刷k7.yaml) · [现有教学实现](./autogame/teach.py) · [模板裁剪](./autogame/teach_crop.py)

我建议把玩家看到的流程做成这样：

1. 玩家说“刷三局 K7”。
2. 程序保留这项任务，展示当前星图：“请点一下 K7 节点。”
3. 玩家点一次，程序自动截取附近区域，在画面上框出它认到的位置。
4. 如果旁边几个节点长得一样，程序请求一张能区分它们的画面，或结合节点名称辨认。
5. 学会后继续原先的三局任务。下次再说 K7，直接使用已经验证过的识别结果。

第一批素材只需要覆盖**实际使用的星图、K7 节点、进图后的战斗画面、结算和再次挑战**。血量、蓝量、背包满等素材，应随对应玩法再补。项目里的游戏者判据文件也明确列出了尚待标定的内容。[当前判据配置](./profiles/tli_phone960/agent/cues.yaml)

**验收**：让首次使用的人从“缺 K7 模板”走到“成功进入 K7”，全程只操作游戏和程序界面，不需要知道模板文件名、坐标、目录或配置格式。

### 6. 保证“点过了”和“做成了”在程序里有区别

这是本次继续看代码时发现的另一个关键缺口。当前指令组执行器下发失败时会记警告，但调用方仍可能把动作记作已点击。点击步骤即使配置了目标画面，在等待达到上限后也可能继续推进。对“点 K7 进图”这种步骤，后果是角色还站在星图上，程序却已经开始等战斗结算。[点击步骤](./autogame/groups.py:940) · [执行结果处理](./autogame/groups.py:1075)

应把每个关键动作拆成三个可区分的状态：**准备执行、命令已发出、画面已证实结果**。进入 K7 要看到进图证据；再次挑战要看到旧结算页退出并进入新一局。超时后重新观察当前画面，只在仍适合执行时有限重试。执行器报错、画面冻结、点击无效，要能分别解释。

**验收**：故意让第一次点 K7 无效、让执行器返回失败、让画面停在旧帧。三种情况都不应被记为进图成功。玩家能看到“还在星图，第一次点击未生效”，开发者能从日志找到对应画面和命令。

## 三、第二阶段，才真正开始支持“我来描述一种新玩法”

前面六项解决的是**可靠地执行已知玩法及其变化**。你更长远的想法还需要一个能力：玩家没有预先写好“刷 K7”这种指令组，也可以把自己平时怎么玩讲给程序听。

建议从这样一段真实说法入手：

> “进图先往前走。遇到怪先打，掉金色就捡。看到宝箱顺路开一下。打完 Boss 回到星图，别点再次挑战。以后我说‘顺路开箱’就按这个来。”

这里需要补四项开发：

| 待开发项 | 玩家最终能得到什么 | 验收重点 |
|---|---|---|
| **把描述拆成步骤和条件** | 程序能区分“先做什么”“遇到什么才做”“什么时候结束”，并复用已有的走、打、捡、交互能力。 | “看到宝箱才开”不会变成每隔几秒按一次交互键；“别点再次挑战”会保留为禁止动作。 |
| **发现缺的能力，只问关键问题** | 程序已经会走、打、捡，只需要玩家教它宝箱长什么样。 | 玩家补完宝箱后，之前说过的顺序、拾取条件和结束方式都还在。 |
| **先在一局里试用，再按需保存** | 玩家说“这次试试”，只影响这次；说“记住，叫顺路开箱”，以后便能按名字调用。 | 试用失败不会改坏旧玩法；保存后可查看、修改或撤销。 |
| **支持途中纠正** | 玩家可以说“这个箱子别开”“这把打完停”“以后粉色也捡”。 | 系统能区分立即生效、本局结束生效和长期保存，并用一句话反馈生效范围。 |

这一阶段最值得坚持的设计原则是：**模型负责理解玩家说的玩法，程序负责检查当前画面是否满足执行条件。** 即使模型正确理解了“看到宝箱就开”，它仍需要从当前画面认出宝箱，并有办法确认这次交互成功。这样你以后换模型或加游戏，已验证的动作和教学材料还可以继续用。

## 四、产品界面应该替玩家承担哪些复杂度

日常使用时，我建议主界面只围绕四件事设计：

- **一个输入框**。既能下任务，也能中途修改要求；语音和打字得到同样的结果。
- **一行当前任务**。例如“正在刷 K7 · 已完成 1/3 局 · 只捡金色 · 第三局结算后停”。玩家一眼能发现程序有没有听错。
- **一个当前动作或卡点**。例如“正在找 K7 节点”“第二局战斗中”“仍在星图，正在重新识别”。需要玩家帮忙时，把截图和操作放在这里。
- **一个随时可用的停止按钮**。停止后明确显示“已停止，完成 1/3 局”。任务自然结束则显示“已完成 3/3 局，停在结算页”。

详细日志、颜色阈值、模板管理、模型设置和调试回放可以继续保留在高级页面。判断主界面有没有做对，可以看一个指标：**为了让第一次任务跑通，玩家被迫离开主界面找设置的次数。**

## 五、我建议的开发顺序

| 顺序 | 这一阶段交付什么 | 怎样判断可以进入下一阶段 |
|---|---|---|
| **第一步：模拟器内按要求停** | 统一启动入口，加入本次任务数据、局数和停止条件，修正执行失败仍推进的问题。 | 输入“刷两局就停”，模拟器准确结算两局，之后持续观察也没有额外操作。 |
| **第二步：真实游戏跑完一句话** | 在你实际玩的客户端补 K7 和结算识别，接入只捡金色的限制，完成一次缺素材教学。 | 在真实游戏完整执行“三局 K7，只捡金色，打完停”，能用画面和日志逐局核对。 |
| **第三步：换说法、换现场仍可靠** | 加入同义表达、重复提交处理、中途改口、卡住解释和断线后的状态判断。 | 换一个人来操作，换一种说法，从星图、战斗中、结算页分别启动，结果都符合明确约定。 |
| **第四步：玩家自己教第二种玩法** | 支持从口述组合步骤、补缺失素材、试用并保存命名玩法。 | 玩家教会“顺路开箱”这类第二种玩法，开发者无需为这一条玩法修改代码。 |

**如果现在只开三个开发任务，我会开这三个：① 统一任务启动并保留整句话的约束；② 实现按结算计数、到数真正停止；③ 在真实客户端跑通 K7 的识别、拾取和结果复核。** 这三项分别回答了玩家最关心的三个问题：它听懂我了吗，它能做成吗，它会按我说的停吗。

> 整理到文档中

<details><summary>2 previous messages</summary>

> 我会把刚才的开发清单整理到项目的 `docs` 目录，保留优先级、代码依据和验收场景，方便后续按项开发。
>
> <details><summary>Created a file, ran 2 commands</summary>
>
> - Ran `Get-ChildItem -Name docs; git status --short; Get-Location`
> - Wrote `./docs/自然语言玩法开发路线图.md` (+122 -0)
> - Ran `$file = Get-Item -LiteralPath 'docs/自然语言玩法开发路线图.md'
> $content = Get-Content -LiteralPath $file.FullName -Raw -Encoding utf8
> $links = [regex]::Matches($content, '\]\((\.\./[^)]+)\)')
> $missing = @($links | Where-Object { -not (Test-Path -LiteralPath (Join-Path $file.DirectoryName $_.Groups[1].Value)) })
> "Links=$($links.Count) Missing=$($missing.Count) Sections=$(([regex]::Matches($content,'(?m)^### [1-6]\.')).Count)"
> git status --short`
>
> </details>
</details>

已整理到项目文档 [《自然语言玩法开发路线图》](./docs/自然语言玩法开发路线图.md)。

文档以“刷三局 K7，只捡金色，第三局打完就停”为首版验收目标，列出了六项待开发能力。每项都写明了现有基础、具体缺口和验收场景，也涵盖了后续如何让玩家用口述教会程序第二种玩法。

建议先按文档中的第一个里程碑推进：**在模拟器里说“刷两局就停”，程序准确完成两局，停在结算页，之后不再发出任何游戏操作。** 这一项跑通，就能同时验证指令理解、局数统计和停止控制。

> 你先试着把之前的代码，不合理 质量低 弃用的都修复修复

<details><summary>5 previous messages</summary>

> 我先检查刚才发现的任务启动和执行问题，优先修复会让程序误报成功、跑错步骤的代码，再用回归测试验证。疑似弃用的代码会先查调用点。
>
> <details><summary>Ran 11 commands</summary>
>
> - Ran `(Get-Content -Encoding utf8 autogame/groups.py)[890..980]
> (Get-Content -Encoding utf8 autogame/server/app.py)[500..515+605..662]
> (Get-Content -Encoding utf8 autogame/assistant/brain.py)[484..510]
> (Get-Content -Encoding utf8 tests/test_groups.py)[247..395]
> rg -n 'def _tpl_dir|def execute\(|GroupRunner\(' autogame tests
> git status --short`
> - Ran `rg -n '_tpl_dir\(|_clicked|_last_frame|last_scene' autogame/assistant/brain.py autogame/groups.py; (Get-Content -Encoding utf8 autogame/executor/base.py)[165..204]; (Get-Content -Encoding utf8 autogame/groups.py)[1016..1054]; rg -n 'api/command|_run_group|action.*command' tests | Select-Object -First 40; Get-Content -Encoding utf8 autogame/assistant/modes.py | Select-String -Pattern 'gate' -Context 1,4; rg -n 'to_thread|brain.ask' autogame/server/app.py | Select-Object -Last 30`
> - Ran `(Get-Content -Encoding utf8 tests/test_assistant.py)[742..762]; (Get-Content -Encoding utf8 autogame/groups.py)[66..108+233..248+725..749]; rg -n '"_last_frame"|\.last_scene\b|_group_tpl_dir' ; (Get-Content -Encoding utf8 autogame/server/app.py)[55..81]; Get-Content -Encoding utf8 profiles/tli_phone960/groups/_world.json -TotalCount 50`
> - Ran `(Get-Content -Encoding utf8 autogame/server/hub.py)[532..569]; (Get-Content -Encoding utf8 autogame/groups.py)[770..835]; rg -n 'def active_generation' -A8 autogame/evolve.py; (Get-Content -Encoding utf8 tests/test_groups.py)[0..86]; rg -n 'def prof|templates_dir' tests/test_assistant.py`
> - Ran `rg -n '_last_bgr|def process_pending' autogame/server/hub.py; rg -n 'def _rig|def prof' -A18 tests/test_assistant.py; rg -n 'class Group:|def active_id' -A12 autogame/groups.py autogame/evolve.py; rg -n 'def start\(' -A9 autogame/decision/fsm.py`
> - Ran `@'
> from pathlib import Path
> def read(p): return Path(p).read_text(encoding="utf-8")
> def save(p,s): Path(p).write_text(s,encoding="utf-8",newline="\n")
> p="autogame/server/app.py"
> a=read(p)
> i=a.index("    def _group_tpl_dir(")
> j=a.index("    @app.get",i)
> a=a[:i]+a[j:]
> a=a.replace("_group_tpl_dir()", "gp.group_templates_dir(profile)")
> i=a.index("        world = gp.load_world(profile)",a.index("async def run_command"))
> j=a.index("        return JSONResponse(out)",a.index('                    "message": f"开始跑',i))+len("        return JSONResponse(out)")
> a=a[:i]+'''        result = gp.start_group(profile, hub, text, force=bool(body.get("force")))
>         return JSONResponse(result)'''+a[j:]
> save(p,a)
> p="autogame/assistant/brain.py"
> a=read(p)
> i=a.index("        world = gp.load_world(self.profile)",a.index("    def _run_group"))
> j=a.index("    def ",a.index('return Path("templates")',i))
> a=a[:i]+'''        result = gp.start_group(self.profile, self.hub, text)
>         if not result["ok"]:
>             return self._out("", result["error"], source="local")
>         return self._out("", result["message"], source="local",
>                          action={"kind": "command", "group": result["group"]})
>
> '''+a[j:]
> save(p,a)
> p="autogame/groups.py"
> a=read(p)
> i=a.index("class GroupRunner:")
> a=a[:i]+'''def group_templates_dir(profile: Any) -> Path:
>     from .evolve import active_generation
>
>     generation = active_generation(profile)
>     if generation is not None:
>         return generation.resolved_templates(profile)
>     return Path(profile.templates_dir)
>
>
> def start_group(profile: Any, hub: Any, text: str, *, force: bool = False) -> dict:
>     """检查并启动指令组；页面和对话使用相同的模板及运行状态。"""
>     from .decision.fsm import State
>
>     world = load_world(profile)
>     match = route(text, load_groups(profile), world)
>     result = match.to_dict()
>     group = match.group
>     if group is None:
>         return {**result, "ok": False, "routed": False,
>                 "error": f"没认出要跑哪一组：{match.why}"}
>
>     result["routed"] = True
>     templates = group_templates_dir(profile)
>     gaps = group.gaps(world, templates)
>     if gaps and not force:
>         return {**result, "ok": False, "ready": False, "gaps": gaps,
>                 "error": "这一组还缺东西，跑不了：" + "；".join(gaps[:3])}
>     if hub is None or hub.executor is None:
>         return {**result, "ok": False, "error": "执行器未连接"}
>     if hub.fsm.state == State.PANIC:
>         return {**result, "ok": False, "error": "现在是急停状态，先解除急停再喊"}
>     gate = getattr(hub.executor, "action_gate", None)
>     if gate is not None and not gate():
>         return {**result, "ok": False, "error": "当前模式不允许操作，请先恢复运行"}
>     if hub.fsm.state == State.PAUSED:
>         hub.fsm.start()
>     hub.ui_task = GroupRunner(group, world, templates, executor=hub.executor, fsm=hub.fsm)
>     return {**result, "ready": True, "steps": len(group.steps),
>             "message": f"开始跑「{group.name}」，共 {len(group.steps)} 步"}
>
>
> '''+a[i:]
> a=a.replace('self._clicked = False\n        self._last_frame = None\n        self.last_scene = ""','self._clicked_at: int | None = None').replace('if not self._clicked:', 'if self._clicked_at is None:').replace('self._clicked = True','self._clicked_at = ts_ms').replace('self._clicked = False','self._clicked_at = None')
> i=a.index('        # 点完了：')
> j=a.index('            self._advance(ts_ms)',i)
> a=a[:i]+'''        # 等点击后的画面稳定；有明确完成条件时，等证据或步骤超时。
>         if ts_ms - self._clicked_at >= 600 and (not s.until or self._scene_is(s.until, scene)):
> '''+a[j:]
> a=a.replace('key = s.target or "a"', '''key = s.target.strip()
>         if not key:
>             raise ValueError("按键步骤缺少键名")''')
> i=a.index('        if self.executor is None:',a.index('    def _exec('))
> j=a.index('    # ---------------- 状态',i)
> a=a[:i]+'''        from .protocol import Command
>
>         if self.executor is None:
>             raise RuntimeError("执行器未连接")
>         if self.executor.execute(Command(**cmd)) is False:
>             raise RuntimeError("执行器未发送命令")
>
> '''+a[j:]
> save(p,a)
> p="tests/test_groups.py"
> a=read(p)
> i=a.rindex("def test_delegate_fails_fast_when_engine_is_paused")
> save(p,a[:i].rstrip()+"\n")
> '@ | .\.venv\Scripts\python.exe -`
> - Ran `git diff --stat; git diff -- autogame/assistant/brain.py; rg -n 'group_templates_dir' -C5 autogame/server/app.py; (Get-Content -Encoding utf8 autogame/groups.py)[1025..1055]; rg -n 'process_pending\('`
> - Ran `@'
> from pathlib import Path
> p=Path("autogame/groups.py")
> s=p.read_text(encoding="utf8")
> a=s.index('            self.log.append({"t": ts_ms, "event": "delegate_no_scene"')
> b=s.index('        # 引擎',a)
> s=s[:a]+'''            self._finish(ts_ms, "缺少场景输入，无法把步骤交给引擎")
>             return []
>         if self.fsm is None:
>             self._finish(ts_ms, "没有可用的游戏引擎")
>             return []
> '''+s[b:]
> s=s.replace('state = str(getattr(self.fsm, "state", "") or "") if self.fsm is not None else ""','state = str(getattr(self.fsm, "state", "") or "")').replace('        if self.fsm is not None:\n            self.fsm.on_scene(scene)','        self.fsm.on_scene(scene)')
> s=s.replace('        if want is False:\n            # 结算页', '        if want is False and "结算" in meta["name"]:\n            # 结算页')
> p.write_text(s,encoding="utf8")
> '@ | .\.venv\Scripts\python.exe -
> @'
>
> @pytest.mark.parametrize("failure", ["rejected", "exception", "disconnected"])
> def test_failed_key_delivery_never_completes_step(failure):
>     def execute(cmd):
>         if failure == "exception":
>             raise OSError("设备离线")
>         return False
>
>     executor = None if failure == "disconnected" else SimpleNamespace(execute=execute)
>     group = gp.Group("g", "测试", steps=[gp.Step("key", target="d")])
>     runner = gp.GroupRunner(group, gp.World(), None, executor=executor)
>     assert runner.tick_frame(_scene(), None) == []
>     assert runner.done and runner.failed and runner.step_i == 0
>     assert all(event["event"] != "key" for event in runner.log)
>
>
> def test_click_waits_from_delivery_and_requires_expected_scene(prof):
>     gp.sync_from_lessons(prof)
>     group = gp.Group("g", "测试", steps=[
>         gp.Step("click", builtin="rechallenge", until="战斗", timeout_s=12)])
>     runner = gp.GroupRunner(group, gp.load_world(prof), None, executor=_Exec())
>     runner.tick_frame(_scene(ts_ms=0, in_game=False), None)
>     hit = SimpleNamespace(x=1, y=2)
>     runner.tick_frame(_scene(ts_ms=6000, in_game=False, rechallenge=hit), None)
>     runner.tick_frame(_scene(ts_ms=6001), None)
>     runner.tick_frame(_scene(ts_ms=7000, in_game=False), None)
>     assert not runner.done
>     runner.tick_frame(_scene(ts_ms=7100), None)
>     assert runner.done and not runner.failed
>
>
> def test_result_button_cannot_confirm_arrival_at_star_map(prof):
>     gp.sync_from_lessons(prof)
>     group = gp.Group("g", "测试", steps=[gp.Step("wait", until="异界星图")])
>     runner = gp.GroupRunner(group, gp.load_world(prof), None)
>     runner.tick_frame(_scene(in_game=False, rechallenge=SimpleNamespace(x=1, y=2)), None)
>     assert not runner.done
>     runner.tick_frame(_scene(ts_ms=50, in_game=False, gate_reason="negative:nether_title"), None)
>     assert runner.done and not runner.failed
>
>
> def test_delegate_without_scene_reports_failure():
>     group = gp.Group("g", "测试", steps=[gp.Step("delegate", until="结算")])
>     runner = gp.GroupRunner(group, gp.World(), None)
>     runner.tick(None, 0)
>     assert runner.done and runner.failed and runner.step_i == 0
> '@ | Add-Content -Encoding utf8 tests/test_groups.py
> @'
>
>
> def test_command_and_assistant_report_same_missing_template(prof):
>     from autogame import groups as gp
>
>     group = gp.Group("k7", "刷K7", steps=[gp.Step("click", target="K7节点")])
>     gp.save_group(prof, group)
>     cfg, hub, _, assistant = _rig(prof)
>     app = create_app(cfg, hub, "", profile=prof)
>     response = TestClient(app).post("/api/command", json={"text": "刷K7"},
>                                     headers={"X-Token": TOKEN}).json()
>     reply = assistant._run_group("刷K7", source="model")
>     assert not response["ok"] and response["gaps"]
>     assert "K7节点" in response["error"] == reply["reply"]
>     assert hub.ui_task is None
> '@ | Add-Content -Encoding utf8 tests/test_assistant.py
> .\.venv\Scripts\python.exe -m pytest -q -o addopts= tests`
> - Ran `@'
> import ast
> from pathlib import Path
> for root in ("autogame","tests","tools"):
>  for p in Path(root).rglob("*.py"):
>   t=ast.parse(p.read_text(encoding="utf-8-sig"))
>   for scope in (t,*[n for n in ast.walk(t) if isinstance(n,ast.ClassDef)]):
>    seen={}
>    for n in scope.body:
>     if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
>      if n.name in seen: print(p,n.name,seen[n.name],n.lineno)
>      seen[n.name]=n.lineno
> '@ | .\.venv\Scripts\python.exe -
> rg -n 'DeprecationWarning|starlette|fastapi|httpx|websockets' requirements* .github pytest.ini
> git diff --check`
> - Ran `@'
> import ast,difflib
> from pathlib import Path
> for p in Path("tests").glob("test*.py"):
>  s=p.read_text(encoding="utf-8")
>  seen={}
>  for f in ast.parse(s).body:
>   if not isinstance(f,ast.FunctionDef):continue
>   if f.name in seen and ast.dump(f)!=ast.dump(seen[f.name]):
>    print(p,f.name)
>    print("\n".join(difflib.unified_diff(ast.unparse(seen[f.name]).splitlines(),ast.unparse(f).splitlines(),n=0))[:1600])
>   seen[f.name]=f
> '@ | .\.venv\Scripts\python.exe -`
> - Ran `(Get-Content -Encoding utf8 autogame/server/hub.py)[269..346]; rg -n 'negative:|gate_reason = ' autogame/vision/detector.py | Select-Object -Last 30; rg -n 'end =|def process_pending|_last_bgr' tests/test* -g '*.py'`
>
> </details>
>
> 已修复两处会误报成功的问题：执行器拒绝命令后，步骤会报告失败；点击后如果没看到指定画面，任务会等待证据或超时。我还查到一批同名测试，已逐一确认它们的测试逻辑完全相同，正在清理重复定义。
>
> <details><summary>Ran 15 commands</summary>
>
> - Ran `@'
> import ast
> from pathlib import Path
> for p in Path("tests").glob("test*.py"):
>  s=p.read_text(encoding="utf-8")
>  lines=s.splitlines(keepends=True)
>  seen={}
>  ranges=[]
>  for f in ast.parse(s).body:
>   if not isinstance(f,ast.FunctionDef):continue
>   if f.name in seen:
>    prev=seen[f.name]
>    assert ast.dump(prev)==ast.dump(f)
>    start=min([prev.lineno]+[d.lineno for d in prev.decorator_list])-1
>    end=prev.end_lineno
>    while end<len(lines) and not lines[end].strip(): end+=1
>    ranges.append((start,end))
>   seen[f.name]=f
>  for start,end in sorted(ranges,reverse=True): del lines[start:end]
>  if ranges: p.write_text("".join(lines),encoding="utf-8")
> p=Path("autogame/server/hub.py")
> s=p.read_text(encoding="utf8")
> i=s.index("                    with self._lock:",s.index("                    task = self.ui_task"))
> j=s.index("                    if task.done",i)
> s=s[:i]+'''                    # 使用刚刚完成场景检测的同一帧；采集端此时可能已经送来了下一帧。
>                     if getattr(task, "wants_scene", False):
>                         await loop.run_in_executor(None, task.tick_frame, scene, self._last_bgr)
>                     else:
>                         await loop.run_in_executor(None, task.tick, self._last_bgr, scene.ts_ms)
> '''+s[j:]
> s=s.replace('                        self.ui_task = None\n                else:', '                        if self.ui_task is task:\n                            self.ui_task = None\n                else:')
> p.write_text(s,encoding="utf8")
> '@ | .\.venv\Scripts\python.exe -
> git diff --stat
> git diff --check`
> - Ran `(Get-Content -Encoding utf8 autogame/server/hub.py)[495..537+562..598]; rg -n 'run_decision_loop|decision_loop' tests | Select-Object -First 25; rg -n 'test_.*frame' tests/test_e2e.py; rg -n 'def _advance|self._clicked' autogame/groups.py
> git status --short`
> - Ran `rg -n '_drain_event_log|\.tick\(.*0\).*delegate' --hidden -g '!.git' -g '!build' -g '!.venv' -g '!*.jsonl' -g '!.scratch' -g '!.pytest_tmp'; (Get-Content -Encoding utf8 autogame/groups.py)[454..537]`
> - Ran `@'
> from pathlib import Path
> p=Path("autogame/server/hub.py")
> s=p.read_text(encoding="utf8")
> i=s.index("    def _drain_event_log")
> j=s.index("    # ------------- 代理帧入口",i)
> s=s[:i]+s[j:]
> s=s.replace("                self._drain_event_log()\n","")
> p.write_text(s,encoding="utf8")
> p=Path("autogame/groups.py")
> s=p.read_text(encoding="utf8").replace("_clicked_at","_sent_at").replace("self._do_key(s, ts_ms)","self._do_key(s, ts_ms, scene)").replace("def _do_key(self, s: Step, ts_ms: int) -> list[str]:","""def _do_key(self, s: Step, ts_ms: int, scene: Any) -> list[str]:
>         if self._sent_at is not None:
>             if self._scene_is(s.until, scene):
>                 self._advance(ts_ms)
>             return []""").replace('        self._advance(ts_ms)\n        return [f"KEY_TAP','        if s.until:\n            self._sent_at = ts_ms\n        else:\n            self._advance(ts_ms)\n        return [f"KEY_TAP')
> p.write_text(s,encoding="utf8")
> '@ | .\.venv\Scripts\python.exe -
> @'
>
>
> def test_key_sent_once_while_waiting_for_scene(prof):
>     gp.sync_from_lessons(prof)
>     group = gp.Group("g", "测试", steps=[gp.Step("key", target="d", until="战斗")])
>     ex = _Exec()
>     runner = gp.GroupRunner(group, gp.load_world(prof), None, executor=ex)
>     runner.tick_frame(_scene(ts_ms=0, in_game=False), None)
>     runner.tick_frame(_scene(ts_ms=200, in_game=False), None)
>     assert not runner.done and len(ex.sent) == 1
>     runner.tick_frame(_scene(ts_ms=400, in_game=True), None)
>     assert runner.done and not runner.failed and len(ex.sent) == 1
> '@ | Add-Content -Encoding utf8 tests/test_groups.py
> .\.venv\Scripts\python.exe -m pytest -q -o addopts= tests/test_groups.py tests/test_assistant.py`
> - Ran `Get-Content -Encoding utf8 tests/test_event_log.py -TotalCount 125; rg -n 'def _note_scene\(|self._decide_event|def health_tick' autogame/server/hub.py; Get-Content -Encoding utf8 autogame/server/hub.py -TotalCount 110; Get-Content requirements.lock -TotalCount 40`
> - Ran `Get-Content -Encoding utf8 tests/test_ui_tasks.py -TotalCount 65; rg -n 'SceneState' -A22 autogame/protocol.py; rg -n 'test.*group|def test' tests/test_ui_tasks.py | Select-Object -Last 16; rg -n 'def test_.*' tests/test_e2e.py`
> - Ran `rg -n 'execute\(|except|skip|timeout|click' autogame/decision/recipe.py | Select-Object -Last 52; Get-Content -Encoding utf8 tests/test_ui_tasks.py | Select-Object -Skip 100 -First 45; git diff --numstat`
> - Ran `(Get-Content -Encoding utf8 autogame/decision/recipe.py)[90..266]; rg -n 'skip_panel_check|skip_button|RecipeRunner\(' --glob '*.py'`
> - Ran `Get-Content -Encoding utf8 autogame/vision/imgio.py -TotalCount 70; Get-Content -Encoding utf8 autogame/decision/recipe.py -TotalCount 38; rg -n 'cv2\.|contextlib|burst_paused' autogame/groups.py autogame/decision/recipe.py; (Get-Content -Encoding utf8 autogame/groups.py)[900..927]`
> - Ran `rg -n 'log\b|time\b|Any\b|np\.' autogame/decision/recipe.py; rg -n 'burst_paused\(' autogame | Select-Object -First 22; (Get-Content -Encoding utf8 autogame/groups.py)[24..55]; rg -n 'has_template' -A11 autogame/groups.py`
> - Ran `(Get-Content -Encoding utf8 tests/test_ui_tasks.py)[197..235]; (Get-Content -Encoding utf8 autogame/executor/base.py)[226..255]; rg -n 'UiSlot' autogame/vision/ui_panels.py | Select-Object -First 4`
> - Ran `@'
> from pathlib import Path
> p=Path("autogame/decision/recipe.py")
> s=p.read_text(encoding="utf8").replace('import contextlib\n\nimport logging\nimport time','import contextlib').replace('from typing import Any\n','').replace('import cv2','import numpy as np').replace('from ..protocol import Command','from ..protocol import Command\nfrom ..vision.imgio import imread_any').replace('log = logging.getLogger(__name__)\n','')
> s=s.replace('        self.step_started_ms = 0','        self.step_started_ms: int | None = None\n        self._clicked_xy: set[tuple[int, int]] = set()').replace('if self.step_started_ms == 0:', 'if self.step_started_ms is None:').replace('if p and Path(p).exists():','if p and p.is_file():').replace('cv2.imread(str(p), cv2.IMREAD_COLOR)', 'imread_any(p)').replace('self.template_path(n) is None','self._button_template(n) is None')
> s=s.replace('def tick(self, frame, ts_ms: int) -> list[dict]:','def tick(self, frame, ts_ms: int) -> list[str]:')
> i=s.index('                    # 无锚点模板')
> j=s.index('            elif "click_slot"',i)
> s=s[:i]+'''                    raise ValueError(f"无法读取面板模板 panel_{step['expect_panel']}.png")
>                 advanced = match_button(frame, anchor, None, threshold=0.6) is not None
> '''+s[j:]
> i=s.index('                if tpl is None:')
> j=s.index('            elif "key"',i)
> s=s[:i]+'''                if tpl is None:
>                     raise ValueError(f"无法读取按钮模板 {step['click_button']}")
>                 hit = match_button(frame, tpl, None, threshold=0.72)
>                 if hit is not None:
>                     cmds.append({"op": "mouse_click", "button": "left",
>                                  "x": hit.x, "y": hit.y})
>                     advanced = True
> '''+s[j:]
> i=s.index('        except Exception as e:')
> j=s.index('        if advanced:',i)
> s=s[:i]+'''
>             if cmds and self.executor is not None:
>                 # 点击确认或选择槽位时应当只发一次。
>                 pause = getattr(self.executor, "burst_paused", None)
>                 with pause() if callable(pause) else contextlib.nullcontext():
>                     for cmd in cmds:
>                         if self.executor.execute(Command(**cmd)) is False:
>                             raise RuntimeError("执行器未发送命令")
>         except Exception as exc:
>             self.failed = f"第 {self.step_i + 1} 步执行失败：{exc}"
>             self.done = True
>             self.log.append({"t": ts_ms, "event": "fail", "reason": self.failed})
>             return []
>
> '''+s[j:]
> s=s.replace('if len(rows) > idx:', 'if 0 <= idx < len(rows):')
> i=s.index('            self.step_started_ms = ts_ms',s.index('        if advanced:'))
> s=s[:i]+s[i:].replace('            self.step_started_ms = ts_ms','            self.step_started_ms = None',1)
> i=s.index('            if flt.get("next"):')
> j=s.index('            return slots[flt["index"]]',i)
> s=s[:i]+'''            for slot in highs:
>                 position = (slot.x, slot.y)
>                 if not flt.get("next") or position not in self._clicked_xy:
>                     self._clicked_xy.add(position)
>                     return slot
>             return None
>         if "index" in flt and 0 <= flt["index"] < len(slots):
> '''+s[j:]
> p.write_text(s,encoding="utf8")
> p=Path("autogame/groups.py")
> s=p.read_text(encoding="utf8").replace('        import cv2\n','        from .vision.imgio import imread_any\n').replace('img = cv2.imread(str(cand), cv2.IMREAD_COLOR)','img = imread_any(cand)').replace('if cand.exists():','if cand.is_file():').replace('(d / tpl).exists() or (d / f"{tpl}.png").exists()','(d / tpl).is_file() or (d / f"{tpl}.png").is_file()')
> p.write_text(s,encoding="utf8")
> '@ | .\.venv\Scripts\python.exe -
> @'
>
>
> def test_corrupt_template_blocks_recipe(tmp_path):
>     (tmp_path / "confirm.png").write_bytes(b"broken")
>     runner = RecipeRunner("确认", [{"click_button": "confirm.png"}], GRID, tmp_path)
>     assert runner.missing_templates() == ["confirm.png"]
>     assert runner.tick(_mk_trade_panel(), 0) == []
>     assert runner.done and runner.failed and runner.step_i == 0
>
>
> def test_recipe_rejected_action_stays_on_failed_step(tmp_path):
>     ex = DryRunExecutor(ExecutorConfig())
>     ex.action_gate = lambda: False
>     runner = RecipeRunner("测试", [{"key": "d"}], GRID, tmp_path, executor=ex)
>     assert runner.tick(None, 0) == []
>     assert runner.done and runner.failed and runner.step_i == 0
>
>
> def test_recipe_wait_can_start_at_timestamp_zero(tmp_path):
>     runner = RecipeRunner("等待", [{"wait_ms": 500}], GRID, tmp_path)
>     runner.tick(None, 0)
>     runner.tick(None, 500)
>     assert runner.done and not runner.failed
>
>
> def test_recipe_next_slot_waits_for_a_different_highlight(tmp_path):
>     panel = _mk_trade_panel()
>     steps = [{"click_slot": {"highlighted": True}},
>              {"click_slot": {"highlighted": True, "next": True}}]
>     runner = RecipeRunner("选天赋", steps, GRID, tmp_path)
>     assert runner.tick(panel, 0)
>     assert runner.tick(panel, 100) == []
>     assert runner.step_i == 1
>     assert runner.tick(_mk_trade_panel(highlight_idx=7), 200)
>     assert runner.done and not runner.failed
> '@ | Add-Content -Encoding utf8 tests/test_ui_tasks.py
> .\.venv\Scripts\python.exe -m pytest -q -o addopts= tests/test_ui_tasks.py`
> - Ran `@'
>
>
> async def test_ui_task_uses_the_frame_that_produced_its_scene(tmp_path, monkeypatch):
>     import asyncio
>     from types import SimpleNamespace
>
>     from autogame.config import AppConfig
>     from autogame.server.hub import Hub
>     from autogame.vision.pipeline import VisionPipeline
>
>     cfg = AppConfig()
>     cfg.server.event_log = str(tmp_path / "events.jsonl")
>     hub = Hub(cfg, DryRunExecutor(cfg.executor), VisionPipeline(cfg.vision))
>     panel = _mk_trade_panel()
>     jpeg = cv2.imencode(".jpg", panel)[1].tobytes()
>     newer = cv2.imencode(".jpg", np.zeros_like(panel))[1].tobytes()
>     received = []
>     successor = object()
>
>     def tick(scene, frame):
>         received.append((scene.ts_ms, frame))
>         hub.ui_task = successor
>
>     hub.ui_task = SimpleNamespace(wants_scene=True, tick_frame=tick, done=True,
>                                   failed="", name="test", step_i=1, steps=[{}])
>     # 模拟新帧恰好在视觉检测结束、UI 任务执行之前抵达。
>     monkeypatch.setattr(hub, "_note_scene", lambda scene: setattr(hub, "_latest_jpeg", newer))
>     completed = asyncio.Event()
>     monkeypatch.setattr(hub, "health_tick", lambda elapsed: completed.set())
>     hub._pending = (jpeg, 123)
>     hub._decide_event.set()
>     worker = asyncio.create_task(hub.decision_loop())
>     try:
>         await asyncio.wait_for(completed.wait(), timeout=5)
>     finally:
>         worker.cancel()
>         with pytest.raises(asyncio.CancelledError):
>             await worker
>     ts, frame = received[0]
>     assert ts == 123
>     assert np.array_equal(frame, cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR))
>     assert hub.ui_task is successor
> '@ | Add-Content -Encoding utf8 tests/test_ui_tasks.py
> .\.venv\Scripts\python.exe -m pytest -q -o addopts= tests/test_ui_tasks.py`
> - Ran `.\.venv\Scripts\python.exe -m pytest -q -rs --cov-report= --cov-fail-under=78`
> - Ran `git diff --check
> git diff -- autogame/decision/recipe.py | Select-Object -Last 84
> git status --short`
>
> </details>
>
> 回归测试已经覆盖了几个实际会出错的场景：损坏的按钮模板、被拒绝的按键、等待下一高亮槽位，以及识别结束后恰好又到了一帧。现在在最终代码上重跑全套测试，并检查仓库的 78% 覆盖率门槛。
</details>

已完成第一轮代码修复，重点处理了会让程序**误报启动、误判完成、点错画面**的问题。

| 修复项 | 现在的行为 |
|---|---|
| 统一任务启动 | 对话和页面共用同一套启动检查。缺模板、处于急停或当前模式禁止操作时，会说明原因，不会回复“开始跑”。 |
| 核实动作结果 | 执行器拒绝命令或报错时，任务停在出错步骤。点击或按键配置了目标画面时，会等到画面出现或超时；等待期间不会反复按键。 |
| 修复画面错位 | 场景识别和 UI 操作现在使用同一帧。即使新截图恰好抵达，也不会拿上一帧的判断去点下一帧。 |
| 修复界面识别与配方 | “再次挑战”按钮只作为结算页的识别依据。损坏的面板或按钮模板会报告失败；要求选择“下一个高亮槽位”时，也不会重复点击原位置。 |
| 清理无效代码 | 删除了空操作、占位逻辑、未使用的状态，以及 18 处被同名定义覆盖的重复测试。删除前核对了每一对测试的逻辑。 |

**最终全量测试：1041 项通过，1 项跳过，覆盖率 81.82%，超过项目要求的 78%。** 跳过的是模拟未安装串口依赖的用例。仍有两条第三方弃用警告，分别来自 Starlette 测试客户端和 Uvicorn WebSocket 后端。

本轮验证覆盖自动化测试和模拟游戏。真实客户端连续刷图、按局数停止，以及“只捡金色”的实际拾取效果，仍是路线图里的后续验收项。

> 继续开发吧，我希望能够兼容所有的游戏，将来我会在rk3566上面安装一个语音，可能直接部署一个agent，然后实时和用户对话，比如用户看程序有一些不够好的地方，可以直接说出来

我会先用 brainstorming 技能梳理这次增量，再检查现有语音、对话和游戏配置接口，重点看玩家在运行中说出问题后，程序能否理解、反馈并保留纠正。

> 就像什么呢，程序是一个会操作电脑会看任务会打怪，知道所有按键的机器人，但是可能不会玩游戏，需要用户一点点的教，做到教什么会什么的效果

<details><summary>2 previous messages</summary>

> 我会按“会操作电脑、玩法要靠人教”的方向检查现有教学链路，重点看一句纠正能否变成下次遇到同一场景时可执行的动作。
>
> <details><summary>Ran 2 commands</summary>
>
> - Ran `Get-Content -Encoding utf8 C:/Users/seal/.codex/skills/brainstorming/SKILL.md`
> - Ran `git status -sb; rg -n 'teach|lesson|经验|教|规则|learn' autogame/assistant/localintent.py autogame/assistant/brain.py | Select-Object -First 65; rg -n 'class |def ' autogame/agent/cues.py | Select-Object -First 45`
>
> </details>
</details>

你想做的是一个**可以带着玩的游戏学徒**。它拿到电脑就会看画面、移动鼠标、按键、读任务文字；进入一款陌生游戏后，你边玩边教它“这个东西叫什么、什么时候动手、怎样才算做对”。以后遇到相同情况，它能自己处理，你也能随时开口纠正它。

我建议第一版把下面这段交互做通：

> **你：** 刚才那个是宝箱，你走过去了。以后看到这种箱子，走近，出现交互提示再按 E。
> **程序：** 是刚才画面左边这个木箱吗？
> **你：** 对。
> **程序：** 好。在这个游戏里，我会走近这种木箱，看到交互提示后按 E。
> **下一次遇到时：** 程序自己认出木箱、走近、等提示、按 E，再看箱子有没有打开。如果没打开，它能告诉你卡在哪一步。

这个例子里，最值得先开发的是**把“刚才那个”与刚才的画面、目标和动作对上**。用户通常是在程序走错、漏捡或误点之后才开口。如果程序只看说话时的最新一帧，宝箱可能已经离开屏幕。项目已经有近期事件、关键帧、游戏操作方案和教学规则，可以从这里接起来。

我会把“学会”定成一个能验证的结果：**下次遇到相似画面，它能认对对象、在正确条件下执行动作，并从画面核实结果。** 只记下了用户原话时，程序可以说“记下了，等下次试”；真正做成后，才说“这条已经验证过”。每条经验跟着游戏保存，A 游戏里教的 `E` 键不会带到 B 游戏。

对你说的跨游戏和 RK3566，我建议做两项设计选择：

- **跨游戏共用教学方式。** “指出对象 → 教动作 → 教成功标志 → 下次验证”这套流程通用。新游戏尽量靠玩家教学补知识。遇到目前无法感知或执行的动作，程序要能说清缺什么。首版最好拿两种不同游戏界面验收，避免把火炬的拾取提示当成所有游戏的规律。
- **语音和打字共用同一套教学逻辑。** RK3566 可以先承担麦克风、播报、打断和会话接入。识别与模型推理放板端还是局域网服务端，等实际板子测过延迟再定。这样将来换语音方案，已经教会的玩法仍能使用。

**我推荐首版采用“平时直接说，指代不清时只点一下”的教学方式。** 纯语音也可以做，但当屏幕上有三个箱子时，指一下往往比来回描述位置更省事。按当前使用的 brainstorming 技能，新功能要先确认交互设计再进入实现。**首版就按“语音或文字纠正 → 找回刚才的画面 → 必要时点一下 → 下次自动执行并验证”来开发，可以吗？**

> 好

<details><summary>2 previous messages</summary>

> 我会把你确认的教学流程写成开发规格，并对照现有代码标出能复用的接口、需要补的环节，以及怎样验证程序真的学会了。
>
> <details><summary>Created a file, ran 2 commands</summary>
>
> - Ran `git status --short --branch; rg -n 'def |class ' autogame/assistant/context.py autogame/teach_crop.py autogame/agent/effects.py | Select-Object -First 62; rg -n 'keyframe|def _note_scene' autogame/server/hub.py | Select-Object -First 35; Get-ChildItem docs -Name`
> - Wrote `./docs/superpowers/specs/2026-11-24-现场教学设计.md` (+44 -0)
> - Ran `$spec='docs/superpowers/specs/2026-11-24-现场教学设计.md'
> git add -- $spec
> if ($LASTEXITCODE -eq 0) { git diff --cached --check -- $spec; if ($LASTEXITCODE -eq 0) { git commit --only -m "记录跨游戏现场教学首版设计" -- $spec } }`
>
> </details>
</details>

已把你确认的方向写进[《游戏现场教学 · 首版设计》](./docs/superpowers/specs/2026-11-24-现场教学设计.md)，本地提交为 `a6ef6c8`。

首版用“教程序开宝箱”验收。你说“刚才那个是宝箱，下次走近，看到提示再按 E”，程序要能找回刚才的画面；指代不清时，让你点一下。**下次遇见时，它要自己认出宝箱、等到提示、按一次 E，再看箱盖有没有打开。** 只有看到约定的结果，才把这条经验标为“已验证”。

设计还明确了两件事：每款游戏分别保存素材、键位和经验；RK3566 的语音入口与文字共用同一套教学逻辑。这样先验证“教了能学会”，之后接语音可以沿用已有成果。

这次提交的是设计文档。按 brainstorming 技能的流程，书面规格需要你审阅后再进入实现。请看一下文档里的验收场景；如果符合你的预期，回复“按文档开发”即可。

> 我想知道我现在这套东西  opencv识别然后发出操作指令，可能还有jev和大模型的参与，能否做到流畅操作和 1秒几次判断呢

<details><summary>2 previous messages</summary>

> 我会看采集帧率、决策循环、执行器限速和模型调用路径，再用现有基准测一下，区分“每秒能判断几次”和“画面出现后多久能按下去”。
>
> <details><summary>Ran 6 commands</summary>
>
> - Ran `Get-Content benchmark_result.json -TotalCount 85; Get-Content -Encoding utf8 scripts/benchmark.py -TotalCount 150`
> - Ran `rg -n 'fps:|max_frame_age|interval_ms|actions_per_sec|timeout|enabled:|vlm|llm|jpeg|width:|height:' config.yaml | Select-Object -First 100; rg -n 'fps|sleep|interval|await' autogame/agent/client.py`
> - Ran `rg -n 'Thread|Executor|async|submit|timeout|chat\(|advise\(' autogame/decision/llm_advisor.py autogame/decision/vlm.py autogame/decision/supervisor.py; rg -n -i '\bjev\b' README.md docs config.yaml; Get-CimInstance Win32_Processor | Select-Object -ExpandProperty Name`
> - Ran `(Get-Content autogame/agent/client.py)[75..106]; rg -n 'def process|def __init__' autogame/vision/pipeline.py; rg -n 'fps|tick_hz' config.yaml run_agent.py run_server.py; rg --files assets | rg 'samples.*(jpg|png)$' | Select-Object -First 10; rg -n 'enable|interval|mode' config.yaml | Select-String '20[0-9]:|21[0-9]:'`
> - Ran `rg -n 'tick_hz' autogame run*.py; (Get-Content autogame/vision/pipeline.py)[30..64+125..150]; (Get-Content autogame/agent/client.py)[115..152]`
> - Ran `@'
> from pathlib import Path
> import cv2, numpy as np, time, logging
> from autogame.config import load_config
> from autogame.vision.pipeline import VisionPipeline
> logging.disable(logging.WARNING)
> cfg=load_config("config.yaml")
> print("motion",cfg.capture.motion_trigger)
> paths=sorted(p for p in Path("assets/samples").glob("real_*") if p.suffix in (".jpg",".png"))
> imgs=[cv2.imread(str(p)) for p in paths]
> for width,height in [(1280,720),(1920,1080)]:
>  frames=[cv2.resize(i,(width,height)) for i in imgs]
>  pipe=VisionPipeline(cfg.vision)
>  times=[]
>  for idx in range(len(frames)*11):
>   start=time.perf_counter()
>   ok,enc=cv2.imencode(".jpg",frames[idx%len(frames)],[cv2.IMWRITE_JPEG_QUALITY,80])
>   assert ok
>   pipe.process(cv2.imdecode(enc,cv2.IMREAD_COLOR))
>   if idx>=len(frames): times.append((time.perf_counter()-start)*1000)
>  print(width,len(imgs),len(times),np.mean(times),np.percentile(times,95))
> '@ | .\.venv\Scripts\python.exe -`
>
> </details>
</details>

**能做到每秒几次判断。按你现在这台电脑的实测，每秒 5 次是合理的第一档目标；当前配置默认每秒采 2 帧，走位的基础节拍约为每秒 1 次。** 所以你现在如果感觉角色走两步、想一下，首先要看采集和动作节拍。

我用项目里的 8 张游戏截图，在你这台 **Ryzen 7 8745H** 上跑了当前视觉管线。每个分辨率预热后测 80 帧，包含 JPEG 编码、解码和 OpenCV 识别：

| 输入画面 | 平均每帧耗时 | 95% 的帧在此时间内完成 |
|---|---:|---:|
| 1280 × 720 | 58 毫秒 | 65 毫秒 |
| 1920 × 1080 | 71 毫秒 | 79 毫秒 |

**换算成游戏里的体感**：每秒看 2 次，怪物如果刚好在两次截图之间出现，光等下一张图就可能要近 **500 毫秒**。提高到每秒 5 次，这段等待缩短到最多约 **200 毫秒**。5 次/秒给每帧留了 200 毫秒预算，本机 720p 的图像处理通常用掉约 60 毫秒。剩余时间还要承担实际截屏、网络、决策、键鼠执行和游戏响应。这次测的是截图回放，**没有测到真实按键生效的总延迟**。

你这套程序里，有三个速度值得分开看：

- **看得多快。** 服务端收到新画面就可以判断，忙时优先处理最新帧。当前 `capture.fps` 是 2。另有一个具体问题：采集端在连接开始时只计算一次帧间隔，运行中从页面改 FPS，当前连接仍可能沿用旧间隔。要做有效对比，可以用目标帧率重新启动采集端。[采集循环](./autogame/agent/client.py:79)
- **动得多快。** `decision.tick_hz` 当前为 1，主要影响走位、探索、导航的基础节拍。把摄像头提到 5 FPS，程序可以更早看见变化，角色仍可能按原来的走位节奏行动。执行器配置的每秒 20 次是限速上限，也不能当作每秒做了 20 次独立判断。[节拍定义](./autogame/limits.py:94) · [当前配置](./config.yaml:50)
- **模型多久参与一次。** 如果你说的“jev”是指项目里的 **VLM（看截图的视觉大模型）**，现有 VLM 和文本顾问已经放在后台线程，默认也未启用。适合你的用法是：**每帧由 OpenCV 和已教规则判断；用户讲话、遇到陌生画面或连续卡住时，再让模型解释和调整。** 这样玩家可以边说，角色边按已学会的规则行动。[视觉顾问](./autogame/decision/vlm.py:141) · [文本顾问](./autogame/decision/llm_advisor.py:92)

**结合你的目标，我会先选 720p、每秒看 5 次，走位单独调到每秒 2～3 次作为试验档。** 拾取、开箱、读任务、一般刷怪值得从这里测起。要判断能否流畅躲技能，最有用的指标是“危险提示第一次出现在屏幕上，到游戏收到闪避按键”的实测延迟，尤其是最慢的那几次。

至于 **RK3566**，如果它负责收音、播报和转发，视觉识别仍在这台电脑上，本次数据可以作为视觉部分的参考。如果 OpenCV 和语音识别也都搬到板上，就需要在板上同时开启两者再测。**目前可以肯定的是这台电脑有每秒 5 次视觉判断的余量；板端和真机操作的流畅度还没有实测结论。**

> 你说的720p是摄像头拍出来的画面清晰度吗

对，如果你用摄像头拍屏幕，我说的 **720p** 就是指送给程序识别的画面分辨率，通常是 **1280 × 720 像素**。你也可以用 1080p 摄像头拍，再缩小到 720p 给 OpenCV 识别。

你目前的项目主要是**直接截取游戏画面**。我刚才的 720p 测试，是把游戏截图缩放到 1280 × 720 后测识别耗时。真实摄像头拍屏还会受对焦、反光和摩尔纹影响，所以同样是 720p，任务小字和按键提示也可能比直接截图更难辨认。

简单记：**720p 管每张图有多少像素，5 FPS 管每秒看几张图。**

> 这个速度足够吗，你看看人家玩火炬之光可能1秒已经做了非常多的事情了，还能提速不

<details><summary>2 previous messages</summary>

> 我会测一下每秒 8 次和 10 次时，这台电脑处理火炬画面还有多少余量，也会检查哪些动作会占住决策循环。这样能判断提速后角色是否真的反应更快。
>
> <details><summary>Ran 2 commands</summary>
>
> - Ran `@'
> import time, cv2, numpy as np, logging
> from pathlib import Path
> from autogame.config import load_config
> from autogame.vision.pipeline import VisionPipeline
> logging.disable(logging.WARNING)
> frames=[cv2.resize(cv2.imread(str(p)),(1280,720)) for p in sorted(Path("assets/samples").glob("real_*")) if p.suffix in (".jpg",".png")]
> for hz in (5,8,10):
>  pipe=VisionPipeline(load_config("config.yaml").vision)
>  def process(i):
>   enc=cv2.imencode(".jpg",frames[i%len(frames)],[cv2.IMWRITE_JPEG_QUALITY,80])[1]
>   pipe.process(cv2.imdecode(enc,cv2.IMREAD_COLOR))
>  for i in range(len(frames)):process(i)
>  n=48
>  start=time.perf_counter()
>  ms=[]
>  misses=0
>  for i in range(n):
>   due=start+i/hz
>   time.sleep(max(0,due-time.perf_counter()))
>   t=time.perf_counter()
>   process(i)
>   end=time.perf_counter()
>   ms.append((end-t)*1000)
>   misses+=int(end>due+1/hz)
>  print(hz,len(frames),n,round(np.percentile(ms,95),1),misses,flush=True)
> '@ | .\.venv\Scripts\python.exe -`
> - Ran `(Get-Content -Encoding utf8 config.yaml)[47..58+137..165+320..365]; rg -n 'sleep\(|hold_ms|burst_paused' autogame/executor/base.py | Select-Object -First 40; rg -n 'def (on_scene|_attack)|attack_interval|tap_recheck' autogame/decision/fsm.py | Select-Object -First 28`
>
> </details>
</details>

**还能提速。对《火炬之光》这类游戏，我建议在你这台电脑上先试每秒 8 次视觉判断。** 当前默认每秒采 2 帧，看两次画面中间隔了 500 毫秒，对快速战斗偏慢。提高到 8 次，间隔缩短到 125 毫秒。至于能否及时躲开 Boss 技能，还要看从危险出现到游戏收到按键的总延迟。

我用项目里的 8 张游戏截图，在这台 Ryzen 7 8745H 上按固定节拍回放。分辨率为 720p，每档测 48 帧，包含 JPEG 编码、解码和当前 OpenCV 视觉处理。

| 目标判断频率 | 每帧时间预算 | 视觉处理耗时（P95） | 错过本帧截止时间 |
|---|---:|---:|---:|
| 5 次/秒 | 200 毫秒 | 81 毫秒 | 0 / 48 |
| **8 次/秒** | **125 毫秒** | **83 毫秒** | **0 / 48** |
| 10 次/秒 | 100 毫秒 | 84 毫秒 | 0 / 48 |

**为什么先选 8 次？** 从 2 次升到 8 次，每次等新画面的间隔少了 **375 毫秒**；从 8 次升到 10 次，只再少 **25 毫秒**。而 10 次档按这次 P95 耗时算，每帧只剩约 16 毫秒余量。这是短时截图回放，实际截屏、网络、键鼠硬件和游戏响应都还要花时间。RK3566 也需要单独实测。

你说玩家一秒能做很多事，这里关键是**动作进行时还能不能继续看、随时改主意**。比如角色可以持续主攻，程序同时观察 Boss；一旦看见危险，就中断攻击去躲。你的配置里，单段鼠标轨迹最长可到 **450 毫秒**，点击还有悬停和按压时间；目前决策循环会等待本次动作处理返回。如果这一段占住了循环，即使采集端每秒送来 10 张图，角色也可能晚半拍。[动作配置](./config.yaml:338) · [决策循环](./autogame/server/hub.py)

所以我会按这个顺序提速：

1. **先把采集提到 8 FPS，测真机。** 用“提示出现 → 游戏收到按键”的延迟验收，同时看拾取误按和漏捡有没有增加。当前采集端在建立连接时计算帧间隔，试不同档位应重新连接。[采集循环](./autogame/agent/client.py:79)
2. **让长动作可以被新画面打断。** 普通走位、持续攻击按自己的节奏执行；出现危险、目标消失或玩家喊停时，取消尚未发出的动作。这比继续把 8 FPS 拉到 10 FPS 更值得优先开发。
3. **把高频识别留给战斗关键信号。** 血条、交互提示、已教会的危险标志可以只检查局部区域；全屏找路、读任务和大模型对话用较低频率运行。

我的判断是：**本机视觉性能已经值得上 8 次/秒做实战；要做到玩家那种流畅感，下一处最该优化的是“边操作边观察，发现变化立刻改动作”。**

> 我将来是要放到rk3566上面的，然后jev使用程序中自带的小模型，只用来快速决断，但是复杂情况还是要用DeepSeek官方api

<details><summary>2 previous messages</summary>

> 我会核对仓库里“小模型”具体指哪一层，以及现有推理接口怎样接 DeepSeek，再按 RK3566 是最终运行设备来判断速度。
>
> <details><summary>Ran a command, searched the web</summary>
>
> Searched the web for `https://api-docs.deepseek.com/`
>
> - Ran `rg -in 'jev|jeva|rknn|onnx|gguf|小模型|deepseek' autogame config.yaml README.md | Select-Object -First 85; rg --files --hidden -g '!.git' -g '!build' -g '!.venv' | rg -i '\.(rknn|onnx|gguf|tflite|pt|safetensors)$' | Select-Object -First 20; (Get-Content -Encoding utf8 config.yaml)[177..249]`
>
> </details>
</details>

你的部署目标可以这样定：**RK3566 负责看画面、执行已学会的玩法和接收语音；本地小模型在几个可行动作里快速做选择；复杂情况才异步问 DeepSeek 官方 API。** 这个分工可行。之前测出的 8 次/秒是 Ryzen 电脑上的视觉回放结果，RK3566 的实际速度还需要单独测。

如果你说的 **JEV** 是程序里的“快速决断”模块，我在仓库里找到对应职责的是 **`laya` 快选择器**。目前项目已经写了三级裁决逻辑，但部署状态有两个关键区别：

- **程序自带的是选择器代码。** 默认配置请求本机 Ollama 的 `qwen2.5:3b`，我在仓库里没有找到随程序打包的模型权重。所以把程序复制到 RK3566，并不会自动得到一个已能运行的小模型。另外，裁决器当前是 `shadow` 模式，只记录建议。[现有裁决配置](./config.yaml:236)
- **复杂规划已预留 DeepSeek 官方接口。** 地址配的是 `https://api.deepseek.com`，仓库里的模型名仍是 `deepseek-chat`。部署时应核对账号可用模型，官方当前列出 `deepseek-flash` 和 `deepseek-v4-pro`。这次没有发起付费请求。[项目配置](./config.yaml:245) · [DeepSeek 官方文档](https://api-docs.deepseek.com/)

**要在板子上玩得流畅，最重要的是让不同难度的判断以不同频率运行。** 拿火炬举例：

| 游戏现场 | 谁来判断 | 怎样执行 |
|---|---|---|
| 已经教过“拾取提示出现就按 A” | RK3566 上的 OpenCV 和本地规则 | 每张新画面都可检查，条件满足就按，不需要等模型。 |
| 同时看到怪、掉落和出口，当前目标是先清怪 | 本地小模型 | 输入识别结果和可选动作，只选“攻击、拾取、前往出口”中的一个。选完以后，本地规则持续执行，直到现场发生变化。 |
| 连续进不了图，或玩家说“以后遇到这种情况先回城整理” | DeepSeek 官方 API | 后台根据任务、近期动作和失败原因给出计划；返回时先核对当前画面，再决定是否采用。 |
| 玩家说“停” | RK3566 本地控制 | 优先打断动作，不排在云端请求后面。 |

这里我最建议你保留一个设计：**用户教会一次，重复遇到就直接用。** 比如第一次遇到宝箱，可以问模型、请玩家指出目标；以后识别到同类宝箱，就由本地规则完成“靠近 → 等提示 → 按键 → 看是否打开”。这样，程序越学越多，常见场景对模型的依赖反而越少。这也最符合你说的“教什么会什么”。

对 RK3566，我会把**每秒 5 次有效视觉判断**作为第一档板端验收目标，也就是每 200 毫秒能处理一张新画面。真正要测三组数据：**只开视觉、视觉加语音、视觉加语音并触发本地小模型**。三组都看“提示出现到实际按键”的 P95 延迟，以及用户说停时，正在运行的动作多久能停。**最有价值的数字是第三组**：它才能告诉你，在用户边教、程序边玩的时候，这块板子到底够不够快。

> 继续搞

<details><summary>4 previous messages</summary>

> 我先把板端测速做成能直接运行的工具，并修复采集帧率热更新。这样拿到 RK3566 后，就能用同一批游戏画面测 5、8、10 FPS，也能验证改帧率后采集端是否真的生效。
>
> <details><summary>Edited a file, ran 12 commands</summary>
>
> - Ran `rg -n 'class CaptureConfig|fps:|def load_config' autogame/config.py; rg -n 'VisionPipeline\(|create_ocr|build_ocr' run_server.py; git status -sb; rg --files -g 'AGENTS.md'`
> - Ran `Get-Content -Encoding utf8 scripts/benchmark.py`
> - Ran `Get-Content -Encoding utf8 autogame/agent/client.py -TotalCount 135; rg -n 'set_capture|_apply_capture_cfg|AgentClient|benchmark.py' tests README.md | Select-Object -First 55`
> - Ran `(Get-Content -Encoding utf8 run_server.py)[130..162]; (Get-Content -Encoding utf8 autogame/config.py)[1399..1428]; rg -n 'push_capture|set_capture' autogame/server/app.py autogame/server/hub.py; Get-Content tests/test_motion_trigger.py -TotalCount 60; rg -n 'def process_pending' -A12 autogame/server/hub.py`
> - Ran `@'
> from pathlib import Path
> p=Path("autogame/agent/client.py")
> s=p.read_text(encoding="utf8").replace("                interval = 1.0 / max(0.5, self.cfg.capture.fps)\n","").replace("                    now = time.monotonic()","                    interval = 1.0 / max(0.5, self.cfg.capture.fps)\n                    now = time.monotonic()",1)
> p.write_text(s,encoding="utf8")
> p=Path("scripts/benchmark.py")
> s=p.read_text(encoding="utf8").replace("import os\n","import os\nimport platform\n")
> s=s.replace("from autogame.config import VisionConfig","from autogame.config import VisionConfig, load_config")
> i=s.index("def main()")
> s=s[:i]+'''def replay_rates(rates: list[int], slots: int, profile: str | None) -> None:
>     """模拟游戏 PC 定时送入 JPEG；板端过载时取最新帧，分别统计丢帧和超期。"""
>     from autogame.vision.imgio import imread_any
>     from autogame.vision.pipeline import VisionPipeline
>
>     cfg = load_config(ROOT / "config.yaml", profile=profile)
>     frames = []
>     for path in sorted((ROOT / "assets/samples").glob("real_*")):
>         if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
>             continue
>         image = imread_any(path)
>         if image is None:
>             raise ValueError(f"无法读取样本 {path}")
>         resized = cv2.resize(image, (1280, 720))
>         ok, jpeg = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, cfg.capture.jpeg_quality])
>         if not ok:
>             raise RuntimeError(f"样本 JPEG 编码失败 {path}")
>         frames.append(jpeg)
>     if not frames:
>         raise ValueError("assets/samples 缺少 real_* 游戏截图")
>     print(f"{platform.machine()}  OpenCV {cv2.__version__}  profile={profile or '默认'}  "
>           f"{len(frames)} 张截图  1280x720  JPEG 质量 {cfg.capture.jpeg_quality}")
>     for fps in rates:
>         pipeline = VisionPipeline(cfg.vision)
>         for jpeg in frames:
>             pipeline.process(cv2.imdecode(jpeg, cv2.IMREAD_COLOR))
>         start = time.perf_counter()
>         slot = late = 0
>         latency = []
>         while slot < slots:
>             delay = start + slot / fps - time.perf_counter()
>             if delay > 0:
>                 time.sleep(delay)
>             latest = int((time.perf_counter() - start) * fps)
>             slot = min(slots - 1, max(slot, latest))
>             jpeg = frames[slot % len(frames)]
>             pipeline.process(cv2.imdecode(jpeg, cv2.IMREAD_COLOR))
>             elapsed = time.perf_counter() - (start + slot / fps)
>             latency.append(elapsed * 1000)
>             late += elapsed > 1 / fps
>             slot += 1
>         print(f"{fps:2} FPS  已处理 {len(latency)}/{slots}  跳帧 {slots - len(latency)}  "
>               f"超期 {late}  到帧至识别完成 P95 {np.percentile(latency, 95):.1f} ms")
>
>
> '''+s[i:]
> s=s.replace("    args = parser.parse_args()","""    parser.add_argument("--replay-fps", type=int, nargs="+", choices=range(1, 31),
>                         metavar="FPS", help="用 720p 游戏截图测板端 JPEG 解码与识别")
>     parser.add_argument("--profile", help="回放使用的游戏配置")
>     args = parser.parse_args()
>     if args.runs < 1:
>         parser.error("--runs 必须为正数")
>     if args.replay_fps:
>         replay_rates(args.replay_fps, args.runs, args.profile)
>         return
>     if args.profile:
>         parser.error("--profile 配合 --replay-fps 使用")""").replace('        from autogame.config import load_config\n        from pathlib import Path\n\n','')
> p.write_text(s,encoding="utf8")
> '@ | .\.venv\Scripts\python.exe -
> Get-Content -Encoding utf8 tests/test_motion_trigger.py -TotalCount 25`
> - Ran `@'
>
>
> async def test_capture_fps_update_changes_pacing_in_same_session():
>     import asyncio
>     from types import SimpleNamespace
>
>     from autogame.config import AppConfig
>
>     cfg = AppConfig()
>     cfg.capture.fps = 30
>     cfg.capture.motion_trigger = False
>     timestamps = []
>     frame = np.zeros((16, 16, 3), dtype=np.uint8)
>     agent = AgentClient(cfg, "http://localhost", capture=SimpleNamespace(grab=lambda: frame))
>     first_frame = asyncio.Event()
>     updated = asyncio.Event()
>
>     class Socket:
>         async def send(self, data):
>             if isinstance(data, str):
>                 return
>             timestamps.append(asyncio.get_running_loop().time())
>             if len(timestamps) == 1:
>                 first_frame.set()
>                 await updated.wait()
>             elif len(timestamps) == 3:
>                 agent.stop()
>
>         async def __aiter__(self):
>             await first_frame.wait()
>             yield '{"type":"set_capture","fps":5}'
>             updated.set()
>
>     await asyncio.wait_for(agent._session(Socket()), timeout=3)
>     assert len(timestamps) == 3
>     assert timestamps[2] - timestamps[1] >= 0.18
> '@ | Add-Content -Encoding utf8 tests/test_motion_trigger.py
> .\.venv\Scripts\python.exe -m pytest -q -o addopts= tests/test_motion_trigger.py`
> - Ran `$env:PYTHONIOENCODING='utf-8'
> .\.venv\Scripts\python.exe scripts/benchmark.py --replay-fps 5 8 10 --runs 48 --profile tli_phone960`
> - Ran `rg -n 'class |def ' autogame/decision/arbiter.py | Select-Object -Last 60; rg -n 'deepseek-chat' -g '!docs/**' | Select-Object -First 25; rg -n 'laya|planner|provider' tools/preflight.py autogame/preflight.py tools/arbiter_demo.py | Select-Object -First 30; rg -n 'assets/samples|benchmark.py' README.md | Select-Object -First 8`
> - Ran `(Get-Content -Encoding utf8 autogame/decision/arbiter.py)[351..427+478..497+591..624]; rg -n 'def test.*(reset|queue|pending|late|stale|thread)' tests/test_arbiter.py; Get-Content -Encoding utf8 README.md -TotalCount 54 | Select-Object -Last 12`
> - Ran `(Get-Content -Encoding utf8 autogame/decision/arbiter.py)[118..163+198..256+426..482]; (Get-Content -Encoding utf8 tests/test_arbiter.py)[26..100+146..194]; rg -n 'arbiter\.reset\(' autogame`
> - Wrote `./README.md` (+12 -0)
> - Ran `(Get-Content -Encoding utf8 autogame/preflight.py)[230..270]; rg -n 'arbiter' tests/test_preflight.py | Select-Object -First 40; rg -n 'model: deepseek-chat|model="deepseek-chat"|default.*deepseek-chat' config.yaml autogame/config.py; (Get-Content -Encoding utf8 autogame/decision/arbiter.py)[426..481]`
> - Ran `(Get-Content -Encoding utf8 autogame/assistant/voice.py)[113..178]; rg -n '^def chat\(' -A23 autogame/decision/llm_client.py; (Get-Content -Encoding utf8 autogame/decision/arbiter.py)[399..426+568..581]; (Get-Content -Encoding utf8 tests/test_motion_trigger.py)[15..40]`
>
> </details>
>
> 火炬配置的 720p 回放已经跑通。我还发现了一个直接影响板端语音响应的问题：目前每说一句话，程序都会重新加载一次识别模型。我会把它改为同一模型复用，并测试连续说话和切换模型目录的情况。
>
> <details><summary>Ran 6 commands</summary>
>
> - Ran `Get-Content -Encoding utf8 autogame/assistant/voice.py -TotalCount 114; rg -n 'transcribe\(|_sherpa|sense_voice|_to_wav_16k' tests; rg -n 'def _to_wav_16k|def _read_wav' -A24 autogame/assistant/voice.py; Get-Content tests/test_motion_trigger.py | Select-Object -Skip 60 -First 20`
> - Ran `@'
> from pathlib import Path
> p=Path("autogame/assistant/voice.py")
> s=p.read_text(encoding="utf8").replace("import subprocess\n","import subprocess\nimport threading\n").replace("MIN_AUDIO_S = 0.2","""MIN_AUDIO_S = 0.2
>
> # 单进程只保留当前识别器；每段录音单独创建 stream。
> _asr_lock = threading.Lock()
> _asr_key = None
> _asr_recognizer = None""")
> i=s.index("        rec = sherpa.OfflineRecognizer.from_sense_voice")
> j=s.index("    except Exception",i)
> s=s[:i]+'''        global _asr_key, _asr_recognizer
>         with _asr_lock:
>             key = (model.resolve(), model.stat().st_mtime_ns, tokens.stat().st_mtime_ns)
>             if key != _asr_key:
>                 # 换模型前释放旧实例，避免板端同时持有两套权重。
>                 _asr_recognizer = None
>                 _asr_key = None
>                 _asr_recognizer = sherpa.OfflineRecognizer.from_sense_voice(
>                     model=str(model), tokens=str(tokens), num_threads=2, use_itn=True)
>                 _asr_key = key
>             stream = _asr_recognizer.create_stream()
>             stream.accept_waveform(rate, samples)
>             _asr_recognizer.decode_stream(stream)
>             text = (stream.result.text or "").strip()
> '''+s[j:]
> p.write_text(s,encoding="utf8")
> p=Path("tests/test_motion_trigger.py")
> s=p.read_text(encoding="utf8")
> i=s.index("def _should_send")
> j=s.index("def test_motion_trigger_static",i)
> s=(s[:i]+s[j:]).replace("_should_send(agent, ", "agent.should_upload(").replace("import cv2\n","")
> p.write_text(s,encoding="utf8")
> '@ | .\.venv\Scripts\python.exe -
> @'
>
>
> def test_offline_voice_reuses_model_and_reloads_on_directory_change(tmp_path, monkeypatch):
>     from autogame.assistant import voice
>
>     loads, streams = [], []
>
>     def load(**kwargs):
>         loads.append(kwargs["model"])
>
>         def create_stream():
>             stream = SimpleNamespace(accept_waveform=lambda rate, samples: None,
>                                      result=SimpleNamespace(text="停"))
>             streams.append(stream)
>             return stream
>
>         return SimpleNamespace(create_stream=create_stream, decode_stream=lambda stream: None)
>
>     fake = SimpleNamespace(OfflineRecognizer=SimpleNamespace(from_sense_voice=load))
>     monkeypatch.setattr(voice, "_asr_key", None)
>     monkeypatch.setattr(voice, "_asr_recognizer", None)
>     monkeypatch.setattr(voice, "_sherpa", lambda: fake)
>     monkeypatch.setattr(voice, "_to_wav_16k", lambda data: data)
>     monkeypatch.setattr(voice, "_read_wav", lambda data: ([0.0] * 4000, 16000))
>     cfg = AppConfig()
>     for name in ("first", "second"):
>         directory = tmp_path / name
>         directory.mkdir()
>         for filename in ("model.onnx", "tokens.txt"):
>             (directory / filename).touch()
>         cfg.assistant.asr_model_dir = str(directory)
>         for _ in range(2):
>             assert voice.transcribe(cfg, b"audio") == "停"
>     assert loads == [str(tmp_path / name / "model.onnx") for name in ("first", "second")]
>     assert len({id(stream) for stream in streams}) == 4
> '@ | Add-Content -Encoding utf8 tests/test_assistant.py
> .\.venv\Scripts\python.exe -m pytest -q -o addopts= tests/test_assistant.py tests/test_motion_trigger.py tests/test_arbiter.py tests/test_e2e.py`
> - Ran `git diff --check
> rg -n 'sherpa-onnx.*可选升级' README.md
> Get-Content -Encoding utf8 tests/test_motion_trigger.py -TotalCount 18
> rg -n 'class .*Capture|target_fps' autogame/agent/capture.py
> rg -n 'def load_config' -A58 autogame/config.py | Select-Object -Last 22
> git status --short`
> - Ran `@'
> from pathlib import Path
> p=Path("autogame/agent/client.py")
> s=p.read_text(encoding="utf8").replace("                    if now - last < interval:\n                        await asyncio.sleep(interval - (now - last))","                    # 处理一帧已超预算时也让接收任务有机会应用新配置。\n                    await asyncio.sleep(max(0.0, interval - (now - last)))\n                    if self._stop.is_set():\n                        break")
> p.write_text(s,encoding="utf8")
> p=Path("tests/test_motion_trigger.py")
> s=p.read_text(encoding="utf8").replace("from autogame.config import CaptureConfig","from autogame.config import AppConfig, CaptureConfig")
> i=s.index("    cfg = CaptureConfig")
> j=s.index("def test_motion_trigger_static",i)
> s=s[:i]+'''    cfg = AppConfig()
>     cfg.capture = CaptureConfig(motion_trigger=motion, motion_hash_thresh=4, motion_force_s=2.0)
>     return AgentClient(cfg, "http://localhost")
>
>
> '''+s[j:]
> s=s.replace("    from autogame.config import AppConfig\n\n","")
> p.write_text(s,encoding="utf8")
> '@ | .\.venv\Scripts\python.exe -
> .\.venv\Scripts\python.exe -m pytest -q -o addopts= tests/test_motion_trigger.py
> git diff --check`
> - Ran `(Get-Content -Encoding utf8 tests/test_e2e.py)[36..82+100..180+210..234]; rg -n 'set_capture|_push_capture' autogame/server/app.py autogame/server/hub.py; rg -n 'class .*Config|fps =' tests/test_e2e.py | Select-Object -First 30`
> - Ran `$env:PYTHONIOENCODING='utf-8'
> .\.venv\Scripts\python.exe -m pytest -q -o addopts= tests/test_assistant.py tests/test_motion_trigger.py tests/test_arbiter.py tests/test_e2e.py`
>
> </details>
</details>

这轮围绕 RK3566 部署改了三处。

- **采集帧率可以在线调整。** 从 2 FPS 调到 5 或 8 FPS 后，采集代理会在当前连接中采用新节拍，无需断开重连。[采集客户端](./autogame/agent/client.py)
- **连续语音复用识别模型。** 以前用户每说一句，服务端都会重新加载一次 SenseVoice。现在同一模型只加载一次，每句话使用独立的识别流。已用测试验证模型复用和目录切换；实际能在板上节省多少时间，还需实测。[语音实现](./autogame/assistant/voice.py)
- **增加了板端视觉测速。** 用火炬配置和仓库里的 8 张游戏截图，按指定节拍回放，分别报告跳帧、超期和识别延迟。在 RK3566 项目目录里可以直接运行：[测速说明](./README.md:50)

```bash
python scripts/benchmark.py --replay-fps 5 8 10 --runs 120 --profile tli_phone960
```

本机先验证了工具：5、8、10 FPS 每档各处理 48 帧，均无跳帧或超期，P95 约 **35 毫秒**。这是 AMD64 电脑上从收到 JPEG 到识别完成的时间。**RK3566 同时跑视觉、语音和本地小模型时能否稳定达到 5 FPS，仍待上板验证。** 这轮没有调用 DeepSeek 官方 API。

相关回归最终 **118 项通过**。首次运行中，模拟拾取闭环有一次未在时限内完成，日志里出现了约 18 秒的判定间隔；重跑通过，长间隔的原因尚未确认。这也是板端验收要同时看超期次数和长时间停顿的原因。

> 还是要做好兼容，我可能会先让你用一些网页游戏做测试，流畅度合格后我再上rk3566

<details><summary>2 previous messages</summary>

> 我会把网页游戏设为上板前的第一轮验收。先让现有测速工具能使用任意游戏的截图、分辨率和配置，再明确哪些指标必须在浏览器实际运行时测。
>
> <details><summary>Edited a file, ran 3 commands</summary>
>
> - Ran `rg -n 'def replay_rates|def main\(|frames =|real_\*|cv2.resize\(image|1280x720|replay_rates\(' scripts/benchmark.py; rg --files profiles/generic_1280x720; Get-Content -Encoding utf8 profiles/generic_1280x720/profile.yaml -TotalCount 40; rg -n 'region|capture' run_agent.py | Select-Object -First 15; Get-ChildItem -Name web`
> - Ran `@'
> from pathlib import Path
> p=Path("scripts/benchmark.py")
> s=p.read_text(encoding="utf8")
> s=s.replace("def replay_rates(rates: list[int], slots: int, profile: str | None) -> None:", """def replay_rates(rates: list[int], slots: int, profile: str | None,
>                  samples_dir: Path | None = None) -> None:""")
> s=s.replace('    for path in sorted((ROOT / "assets/samples").glob("real_*")):', '''    sizes = set()
>     directory = samples_dir if samples_dir is not None else ROOT / "assets/samples"
>     if not directory.is_dir():
>         raise ValueError(f"截图目录不存在：{directory}")
>     pattern = "*" if samples_dir is not None else "real_*"
>     for path in sorted(directory.glob(pattern)):
>         if not path.is_file():
>             continue''')
> s=s.replace('        resized = cv2.resize(image, (1280, 720))\n        ok, jpeg = cv2.imencode(".jpg", resized,','''        if samples_dir is None:
>             image = cv2.resize(image, (1280, 720))
>         height, width = image.shape[:2]
>         sizes.add((width, height))
>         ok, jpeg = cv2.imencode(".jpg", image,''').replace('        raise ValueError("assets/samples 缺少 real_* 游戏截图")','        raise ValueError(f"{directory} 中没有可回放的 PNG 或 JPEG 截图")\n    dimensions = ", ".join(f"{w}x{h}" for w, h in sorted(sizes))').replace('{len(frames)} 张截图  1280x720','{len(frames)} 张截图  {dimensions}')
> s=s.replace('    args = parser.parse_args()', '''    parser.add_argument("--samples-dir", type=Path,
>                         help="使用此目录的 PNG/JPEG 原尺寸截图，配合 --replay-fps")
>     args = parser.parse_args()''').replace('        replay_rates(args.replay_fps, args.runs, args.profile)','        try:\n            replay_rates(args.replay_fps, args.runs, args.profile, args.samples_dir)\n        except ValueError as exc:\n            parser.error(str(exc))').replace('    if args.profile:\n        parser.error("--profile 配合 --replay-fps 使用")','    if args.profile or args.samples_dir is not None:\n        parser.error("--profile 和 --samples-dir 配合 --replay-fps 使用")')
> p.write_text(s,encoding="utf8")
> '@ | .\.venv\Scripts\python.exe -
> Get-ChildItem assets/samples -File | Select-Object -First 15 -ExpandProperty Name`
> - Wrote `./README.md` (+14 -0)
> - Ran `$env:PYTHONIOENCODING='utf-8'
> @'
> from tempfile import TemporaryDirectory
> from pathlib import Path
> import cv2, numpy as np, subprocess, sys
> with TemporaryDirectory() as folder:
>  d=Path(folder)
>  for w,h,suffix in [(360,640,"png"),(960,540,"jpg")]:
>   ok,buf=cv2.imencode("."+suffix,np.zeros((h,w,3),np.uint8))
>   assert ok
>   (d/f"{w}.{suffix}").write_bytes(buf.tobytes())
>  cmd=[sys.executable,"scripts/benchmark.py","--replay-fps","5","--runs","3","--samples-dir",folder]
>  r=subprocess.run(cmd,capture_output=True,encoding="utf8",check=True)
>  print(r.stdout.strip())
>  assert "360x640" in r.stdout and "960x540" in r.stdout
>  for p in d.iterdir(): p.unlink()
>  r=subprocess.run(cmd,capture_output=True,encoding="utf8")
>  assert r.returncode==2 and "PNG" in r.stderr
>  print("empty directory validation passed")
> '@ | .\.venv\Scripts\python.exe -
> .\.venv\Scripts\python.exe scripts/benchmark.py --replay-fps 5 --runs 2 --profile tli_phone960
> git diff --check -- scripts/benchmark.py README.md`
>
> </details>
</details>

按你的顺序来：**先在 PC 上跑真实网页游戏，操作流畅、识别准确后，再用同一套任务验收 RK3566。**

我已经改了[测速工具](./scripts/benchmark.py)，现在可以传入任意游戏的截图目录，保留原始分辨率，也可以为每款游戏指定独立配置。已验证竖屏 `360×640`、横屏 `960×540` 和原有火炬回放都能运行。这次验证的是回放工具，网页游戏实玩还没开始。

网页实测会走程序自己的**屏幕采集 → 看图判断 → 鼠标键盘操作**链路。选游戏时，最好一款偏点选，一款需要快速反应，分别检验两件事：

- **点得准。** 浏览器缩放、窗口移动、菜单遮挡后，还能找到正确目标；失去焦点时不会把操作发到别处。
- **反应来得及。** 记录从提示出现到游戏实际响应的时间，统计漏点、错点和最长停顿。即使平均帧率够高，只要关键提示经常错过，也不能算合格。

具体流程已写进[网页游戏验收说明](./README.md:62)。等你选好第一款，发我**游戏网址和一个你希望它学会的动作**，就能从这个动作开始实测。

> 继续优化程序，我理解各个部分应该是异步 的，不能互相等待，是不是这样

<details><summary>5 previous messages</summary>

> 采集、识别和模型请求可以并行；一次点击是否成功，必须等后续画面确认。我会检查这两类等待在代码里有没有混在一起，先修会拖住实时判断、或让过时结果继续执行的问题。
>
> <details><summary>Ran 11 commands</summary>
>
> - Ran `(Get-Content -Encoding utf8 autogame/decision/arbiter.py)[225..273+355..400+425..482+608..620]; rg -n 'arbiter\.reset|def (stop|panic|start)\(' autogame/decision/fsm.py; rg -n 'await |lock' autogame/server/hub.py | Select-Object -Last 48`
> - Ran `git status -sb; rg -n 'def _arb|def _wait_idle|class Clock|reset\(|Stage|import threading' tests/test_arbiter.py | Select-Object -First 28`
> - Ran `(Get-Content -Encoding utf8 autogame/decision/llm_advisor.py)[45..102]; (Get-Content -Encoding utf8 autogame/agent/client.py)[60..108+132..161]; rg -n 'to_thread\(|run_in_executor|async def' autogame/server/app.py | Select-Object -Last 42`
> - Ran `(Get-Content -Encoding utf8 autogame/server/hub.py)[505..577]; (Get-Content -Encoding utf8 autogame/decision/fsm.py)[232..281]; rg -n 'decision_loop\(|_last_bgr|_note_scene\(' autogame tests; rg -n 'frame_age_ms' -A17 autogame/protocol.py; rg -n 'decision_loop|cancel\(' autogame/server/app.py`
> - Ran `(Get-Content -Encoding utf8 autogame/server/app.py)[80..109]; (Get-Content -Encoding utf8 autogame/server/hub.py)[125..150+510..579]; Get-Content -Encoding utf8 tests/test_ui_tasks.py | Select-Object -Last 55; rg -n 'def _emit\(|def _ask_laya|def _may_return' -A12 autogame/decision/arbiter.py; rg -n 'requires-python|3\.10|3\.11' README.md .github/workflows/ci.yml | Select-Object -First 10`
> - Ran `@'
> from pathlib import Path
> p=Path("autogame/server/hub.py")
> s=p.read_text(encoding="utf8")
> i=s.index("        \"\"\"决策循环",s.index("    async def decision_loop"))
> j=s.index("        while True:",i)
> s=s[:i]+'''        """视觉和动作分别串行处理，二者之间只保留最新的完整识别结果。"""
>         scenes = asyncio.Queue(maxsize=1)
>         async with asyncio.TaskGroup() as tasks:
>             tasks.create_task(self._vision_loop(scenes))
>             tasks.create_task(self._action_loop(scenes))
>
>     async def _vision_loop(self, scenes: asyncio.Queue) -> None:
> '''+s[j:]
> i=s.index("            scene = await loop.run_in_executor(None, self.process_pending")
> j=s.index("            try:\n                if self.ui_task",i)
> s=s[:i]+'''            try:
>                 scene = await loop.run_in_executor(None, self.process_pending, jpeg, ts)
>                 if scene is None:
>                     continue
>                 self._note_scene(scene)
>             except Exception:
>                 log.exception("视觉检测失败，等待下一帧")
>                 continue
>             if scenes.full():
>                 scenes.get_nowait()
>             scenes.put_nowait((scene, self._last_bgr, t0, self.ui_task))
>
>     async def _action_loop(self, scenes: asyncio.Queue) -> None:
>         loop = asyncio.get_running_loop()
>         while True:
>             scene, frame, t0, task = await scenes.get()
>             if not self._may_decide() or self.ui_task is not task:
>                 continue
>             scene.age_ms = round(frame_age_ms(scene.ts_ms), 1)
>             if scene.age_ms > self.cfg.capture.max_frame_age_ms:
>                 self._dropped_stale += 1
>                 continue
> '''+s[j:]
> i=s.index("            try:\n                if self.ui_task",i)
> j=s.index("    # ------------- 游戏者",i)
> block=s[i:j].replace("if self.ui_task is not None:", "if task is not None:").replace("                    task = self.ui_task\n","").replace("self._last_bgr","frame")
> k=block.index("                    # 检测完")
> block=block[:k]+block[block.index("                    player =",k):]
> s=s[:i]+block+s[j:]
> p.write_text(s,encoding="utf8")
> p=Path("tests/test_ui_tasks.py")
> s=p.read_text(encoding="utf8").replace("    hub._pending = (jpeg, 123)",'    import time\n    captured_ts = int(time.time() * 1000) & 0xFFFFFFFF\n    hub._pending = (jpeg, captured_ts)').replace("    assert ts == 123","    assert ts == captured_ts")
> p.write_text(s,encoding="utf8")
> '@ | .\.venv\Scripts\python.exe -
> rg -n 'class CaptureConfig|max_frame_age_ms' autogame/config.py | Select-Object -First 6
> git diff --check -- autogame/server/hub.py tests/test_ui_tasks.py`
> - Ran `@'
> from pathlib import Path
> p=Path("autogame/server/hub.py")
> s=p.read_text(encoding="utf8").replace("            jpeg, ts = pending\n            try:", "            jpeg, ts = pending\n            task = self.ui_task\n            try:").replace("scenes.put_nowait((scene, self._last_bgr, t0, self.ui_task))","scenes.put_nowait((scene, self._last_bgr, t0, task))")
> p.write_text(s,encoding="utf8")
> '@ | .\.venv\Scripts\python.exe -
> @'
>
>
> async def test_slow_action_keeps_seeing_frames_and_skips_superseded_results(tmp_path, monkeypatch):
>     import asyncio
>     import threading
>     import time
>     from types import SimpleNamespace
>
>     from autogame.config import AppConfig
>     from autogame.server.hub import Hub
>     from autogame.vision.pipeline import VisionPipeline
>
>     cfg = AppConfig()
>     cfg.server.event_log = str(tmp_path / "events.jsonl")
>     hub = Hub(cfg, DryRunExecutor(cfg.executor), VisionPipeline(cfg.vision))
>     loop = asyncio.get_running_loop()
>     started, finished = asyncio.Event(), asyncio.Event()
>     release = threading.Event()
>     observed = asyncio.Queue()
>     acted = []
>     timestamp = int(time.time() * 1000) & 0xFFFFFFFF
>
>     def recognize(frame, ts):
>         hub._last_bgr = frame
>         return SimpleNamespace(ts_ms=ts)
>
>     def tick(scene, frame):
>         acted.append((scene.ts_ms, frame))
>         if len(acted) == 1:
>             loop.call_soon_threadsafe(started.set)
>             release.wait(timeout=5)
>         else:
>             loop.call_soon_threadsafe(finished.set)
>
>     monkeypatch.setattr(hub, "process_pending", recognize)
>     monkeypatch.setattr(hub, "_note_scene", lambda scene: observed.put_nowait(scene.ts_ms))
>     hub.ui_task = SimpleNamespace(wants_scene=True, tick_frame=tick, done=False, failed="")
>     worker = asyncio.create_task(hub.decision_loop())
>     try:
>         for index in range(3):
>             hub._pending = (bytes([index]), timestamp + index)
>             hub._decide_event.set()
>             assert await asyncio.wait_for(observed.get(), 2) == timestamp + index
>             if index == 0:
>                 await asyncio.wait_for(started.wait(), 2)
>         assert acted == [(timestamp, bytes([0]))]
>         release.set()
>         await asyncio.wait_for(finished.wait(), 2)
>         assert acted == [(timestamp, bytes([0])), (timestamp + 2, bytes([2]))]
>     finally:
>         release.set()
>         worker.cancel()
>         with pytest.raises(asyncio.CancelledError):
>             await worker
> '@ | Add-Content -Encoding utf8 tests/test_ui_tasks.py
> .\.venv\Scripts\python.exe -m pytest -q -o addopts= tests/test_ui_tasks.py tests/test_keyframes.py tests/test_monitor.py`
> - Ran `rg -n 'self.sent|journal.append' autogame/executor/base.py; (Get-Content -Encoding utf8 autogame/server/hub.py)[506..595]; (Get-Content -Encoding utf8 autogame/decision/fsm.py)[249..276]; rg -n '_ask_planner\(' autogame tests; (Get-Content -Encoding utf8 autogame/decision/knowledge.py | Select-String 'def remember' -Context 0,18)`
> - Ran `@'
> from pathlib import Path
> p=Path("autogame/server/hub.py")
> s=p.read_text(encoding="utf8").replace("                pending = self._pending\n                self._pending = None      #", "                pending = self._pending\n                sequence = self._frame_seq\n                self._pending = None      #").replace("scenes.put_nowait((scene, self._last_bgr, t0, task))","scenes.put_nowait((scene, self._last_bgr, t0, task, sequence))").replace("        while True:\n            scene, frame, t0, task = await scenes.get()","        last_input_sequence = -1\n        while True:\n            scene, frame, t0, task, sequence = await scenes.get()\n            # 核实动作结果时，必须使用指令完成后才收到的帧。\n            if sequence <= last_input_sequence:\n                continue").replace("            try:\n                if task is not None:", "            sent_before = self.executor.sent\n            try:\n                if task is not None:").replace("                # 体检放在 finally", "                if self.executor.sent != sent_before:\n                    with self._lock:\n                        last_input_sequence = self._frame_seq\n                # 体检放在 finally")
> p.write_text(s,encoding="utf8")
> '@ | .\.venv\Scripts\python.exe -
> rg -n 'last_input_sequence|sequence = self._frame_seq|sent_before' autogame/server/hub.py
> .\.venv\Scripts\python.exe -m pytest -q -o addopts= tests/test_e2e.py tests/test_ui_tasks.py`
> - Ran `@'
> from pathlib import Path
> p=Path("tests/test_ui_tasks.py")
> s=p.read_text(encoding="utf8")
> i=s.index('async def test_slow_action_keeps_seeing_frames')
> s=s[:i]+s[i:].replace('async def test_slow_action_keeps_seeing_frames_and_skips_superseded_results(tmp_path, monkeypatch):','''@pytest.mark.parametrize("sends_input", [False, True])
> async def test_slow_action_keeps_seeing_frames_and_skips_superseded_results(
>         tmp_path, monkeypatch, sends_input):''').replace('    started, finished = asyncio.Event(), asyncio.Event()','    started, finished, first_done = asyncio.Event(), asyncio.Event(), asyncio.Event()').replace('            release.wait(timeout=5)','            release.wait(timeout=5)\n            if sends_input:\n                hub.executor.sent += 1').replace('    worker = asyncio.create_task(hub.decision_loop())','    monkeypatch.setattr(hub, "health_tick", lambda elapsed: first_done.set())\n    worker = asyncio.create_task(hub.decision_loop())').replace('            hub._pending = (bytes([index]), timestamp + index)','            hub._frame_seq += 1\n            hub._pending = (bytes([index]), timestamp + index)').replace('        await asyncio.wait_for(finished.wait(), 2)\n        assert acted == [(timestamp, bytes([0])), (timestamp + 2, bytes([2]))]','''        expected = 2
>         if sends_input:
>             await asyncio.wait_for(first_done.wait(), 2)
>             expected = 3
>             hub._frame_seq += 1
>             hub._pending = (bytes([3]), timestamp + 3)
>             hub._decide_event.set()
>         await asyncio.wait_for(finished.wait(), 2)
>         assert acted == [(timestamp, bytes([0])), (timestamp + expected, bytes([expected]))]''')
> p.write_text(s,encoding="utf8")
> '@ | .\.venv\Scripts\python.exe -
> .\.venv\Scripts\python.exe -m pytest -q -o addopts= tests/test_ui_tasks.py -k slow_action`
> - Ran `(Get-Content -Encoding utf8 autogame/decision/arbiter.py)[270..324]; rg -n 'rule|_busy' tests/test_arbiter.py | Select-Object -Last 30`
>
> </details>
>
> 已经把视觉识别和动作执行拆开，并用测试卡住第一个动作：期间视觉仍能处理后续两帧，动作端也不会把旧帧逐张补跑。接下来我会补上模型请求这一侧，防止暂停前发出的建议在恢复后重新入队。
>
> <details><summary>Ran 7 commands</summary>
>
> - Ran `@'
> from pathlib import Path
> p=Path("autogame/decision/arbiter.py")
> s=p.read_text(encoding="utf8").replace("        self._busy = False\n        self._queue:", "        self._busy = False\n        self._request_epoch = 0\n        self._queue:",1)
> s=s.replace('            if self._busy:\n                # 等模型期间：不许站着不动\n                return self._may_return(self._keep_alive(probe, now))\n            if self._queue:', '            if self._queue:')
> s=s.replace("        trigger = self._need_help(probe, idle_s, now)",'''        with self._lock:
>             if self._busy:
>                 return self._may_return(self._keep_alive(probe, now))
>
>         trigger = self._need_help(probe, idle_s, now)''')
> s=s.replace("            self._busy = True\n            self._last_ask", "            if self._busy:\n                return\n            epoch = self._request_epoch\n            self._busy = True\n            self._last_ask")
> s=s.replace("            ok = False\n            try:\n                call = self._ask_laya", "            try:\n                call = self._ask_laya")
> i=s.index("                if call is not None:",s.index("                call = self._ask_laya"))
> j=s.index("            except Exception",i)
> s=s[:i]+'''                with self._lock:
>                     if epoch != self._request_epoch:
>                         return
>                     if call is not None:
>                         self._queue.append(call)
>                         self.stats["l1_hits"] += 1
>                         self._fail_streak = 0
>                         return
>                     self.stats["l1_others"] += 1
>                 calls = self._ask_planner(ctx, probe, now, epoch)
>                 with self._lock:
>                     if epoch == self._request_epoch:
>                         self._queue.extend(calls)
>                         self._fail_streak = 0
>                         if calls:
>                             self.stats["l2_plans"] += 1
> '''+s[j:]
> s=s.replace('                    self.stats["fail"] += 1','                    if epoch != self._request_epoch:\n                        return\n                    self.stats["fail"] += 1',1).replace("                _ = ok\n","")
> s=s.replace('                     now: float) -> list[Call]:','                     now: float, epoch: int) -> list[Call]:',1)
> i=s.index("        obj = _parse(raw)",s.index("    def _ask_planner"))
> s=s[:i]+'''        with self._lock:
>             if epoch != self._request_epoch:
>                 return []
> '''+s[i:]
> s=s.replace("    def reset(self) -> None:\n        with self._lock:", "    def reset(self) -> None:\n        with self._lock:\n            self._request_epoch += 1")
> p.write_text(s,encoding="utf8")
> p=Path("autogame/decision/fsm.py")
> s=p.read_text(encoding="utf8").replace('        self.state = State.PAUSED\n        self._drop_target("stopped")','        self.state = State.PAUSED\n        self.arbiter.reset()\n        self._drop_target("stopped")').replace('        self.exec.panic()\n        self._emit_event("panic")','        self.exec.panic()\n        self.arbiter.reset()\n        self._emit_event("panic")')
> p.write_text(s,encoding="utf8")
> '@ | .\.venv\Scripts\python.exe -
> rg -n 'import pytest|def _ask_planner' tests/test_arbiter.py autogame/decision/arbiter.py
> git diff --check`
> - Ran `(Get-Content -Encoding utf8 autogame/decision/arbiter.py)[543..580]; rg -n 'def snapshot\(' -A14 autogame/decision/knowledge.py; rg -n 'def health_tick' -A22 autogame/server/hub.py`
> - Ran `@'
>
>
> @pytest.mark.parametrize("slow_model", ["fake-laya", "fake-planner"])
> def test_late_model_reply_is_discarded_after_reset(tmp_path, slow_model):
>     import threading
>
>     entered, release = threading.Event(), threading.Event()
>
>     def reply(cfg, system, user):
>         if cfg.model == slow_model:
>             entered.set()
>             assert release.wait(3)
>         if cfg.model == "fake-laya":
>             return json.dumps({"action": "others", "confidence": 0.1})
>         return json.dumps({"plan": [{"action": "explore", "params": {}}],
>                            "confidence": 0.9})
>
>     arb, kb, calls, clock = _arb(tmp_path, reply=reply)
>     arb.tick(_probe(), clock(), idle_s=5)
>     try:
>         assert entered.wait(2)
>         arb.reset()
>     finally:
>         release.set()
>     _wait_idle(arb)
>     assert arb.snapshot()["queued"] == 0
>     assert kb.stats["remembered"] == 0
>     assert calls == (["fake-laya"] if slow_model == "fake-laya"
>                      else ["fake-laya", "fake-planner"])
>
>
> def test_local_rule_can_act_while_model_is_in_flight(tmp_path, monkeypatch):
>     import threading
>
>     entered, release = threading.Event(), threading.Event()
>
>     def reply(cfg, system, user):
>         entered.set()
>         assert release.wait(3)
>         return json.dumps({"action": "explore", "confidence": 0.9})
>
>     arb, _, calls, clock = _arb(tmp_path, reply=reply)
>     arb.tick(_probe(), clock(), idle_s=5)
>     try:
>         assert entered.wait(2)
>         rule = arb._emit("explore", {}, Stage.RULE, "", "本地规则", clock())
>         monkeypatch.setattr(arb, "_decide_by_rules", lambda *args: rule)
>         assert arb.tick(_probe(), clock(), idle_s=5) is rule
>         assert calls == ["fake-laya"]
>     finally:
>         release.set()
>         _wait_idle(arb)
> '@ | Add-Content -Encoding utf8 tests/test_arbiter.py
> .\.venv\Scripts\python.exe -m pytest -q -o addopts= tests/test_arbiter.py tests/test_fsm.py tests/test_ui_tasks.py`
> - Ran `$env:PYTHONIOENCODING='utf-8'
> .\.venv\Scripts\python.exe -m pytest -q -rs -o addopts= tests`
> - Ran `git diff --check; rg -n 'async def decision_loop|async def _action_loop|def _ask\(|def reset\(' autogame/server/hub.py autogame/decision/arbiter.py; rg -n 'requires-python|Python 3\.10|Python 3\.11' README.md deploy`
> - Ran `rg -n '3\.10|3\.9|3\.11\+|Python ≥|Python >=' -g '*.md' -g '*.sh' -g '*.toml' | Select-Object -First 24`
> - Ran `@'
> from pathlib import Path
> p=Path("autogame/server/hub.py")
> s=p.read_text(encoding="utf8").replace('''        async with asyncio.TaskGroup() as tasks:
>             tasks.create_task(self._vision_loop(scenes))
>             tasks.create_task(self._action_loop(scenes))''','''        workers = [asyncio.create_task(self._vision_loop(scenes), name="vision"),
>                    asyncio.create_task(self._action_loop(scenes), name="actions")]
>         try:
>             await asyncio.gather(*workers)
>         finally:
>             for worker in workers:
>                 worker.cancel()
>             await asyncio.gather(*workers, return_exceptions=True)''')
> p.write_text(s,encoding="utf8")
> '@ | .\.venv\Scripts\python.exe -
> .\.venv\Scripts\python.exe -m pytest -q -o addopts= tests/test_ui_tasks.py`
>
> </details>
>
> System error
>
> You’ve hit your usage limit. Upgrade to Pro (https://chatgpt.com/explore/pro), visit https://chatgpt.com/settings/usage to purchase more credits or try again at 4:48 PM.
</details>

> 继续

<details><summary>2 previous messages</summary>

> 我继续做整体验证。并发回归已经通过，包括“动作未结束时继续识别”和“暂停后丢弃迟到的模型回复”。我也核对了部署脚本，保留了 Python 3.10 兼容性，避免板端因为并发改动而被迫升级。
>
> <details><summary>Ran 4 commands</summary>
>
> - Ran `@'
> from pathlib import Path
> p=Path("autogame/decision/arbiter.py")
> s=p.read_text(encoding="utf8")
> s=s.replace('        ctx = self._context(fp, probe, now, trigger, idle_s, intent)\n\n        def _run()', '        probe = dict(probe)\n\n        def _run()').replace('            try:\n                call = self._ask_laya(ctx, probe, now)', '''            try:
>                 ctx = self._context(fp, probe, now, trigger, idle_s, intent)
>                 with self._lock:
>                     if epoch != self._request_epoch:
>                         return
>                 call = self._ask_laya(ctx, probe, now)''')
> p.write_text(s,encoding="utf8")
> '@ | .\.venv\Scripts\python.exe -
> .\.venv\Scripts\python.exe -m pytest -q -o addopts= tests/test_arbiter.py tests/test_fsm.py
> git diff --check`
> - Ran `$env:PYTHONIOENCODING='utf-8'
> .\.venv\Scripts\python.exe -m pytest -q -o addopts= tests/test_e2e.py tests/test_ui_tasks.py tests/test_arbiter.py tests/test_fsm.py`
> - Ran `rg -n 'dropped_stale|processed_seq|frame_seq' autogame/server/hub.py; rg -n 'dropped_stale|processed_seq' web tests | Select-Object -First 22; rg -n 'def snapshot' -A60 autogame/server/hub.py | Select-Object -First 52`
> - Ran `@'
> from pathlib import Path
> p=Path("autogame/server/hub.py")
> s=p.read_text(encoding="utf8").replace("        self._history: deque[dict]","        self._scenes_replaced = 0\n        self._scenes_before_input = 0\n        self._scenes_expired = 0\n        self._history: deque[dict]",1)
> s=s.replace("            if scenes.full():\n                scenes.get_nowait()", "            if scenes.full():\n                scenes.get_nowait()\n                self._scenes_replaced += 1").replace("            if sequence <= last_input_sequence:\n                continue","            if sequence <= last_input_sequence:\n                self._scenes_before_input += 1\n                continue").replace("            if scene.age_ms > self.cfg.capture.max_frame_age_ms:\n                self._dropped_stale += 1","            if scene.age_ms > self.cfg.capture.max_frame_age_ms:\n                self._scenes_expired += 1")
> s=s.replace('            "dropped_stale": self._dropped_stale,','''            "dropped_stale": self._dropped_stale,
>             "scenes_replaced": self._scenes_replaced,
>             "scenes_before_input": self._scenes_before_input,
>             "scenes_expired": self._scenes_expired,''')
> p.write_text(s,encoding="utf8")
> p=Path("tests/test_ui_tasks.py")
> s=p.read_text(encoding="utf8").replace("        assert acted == [(timestamp, bytes([0])), (timestamp + expected, bytes([expected]))]","""        assert acted == [(timestamp, bytes([0])), (timestamp + expected, bytes([expected]))]
>         stats = hub.snapshot()
>         assert stats["scenes_replaced"] == 1
>         assert stats["scenes_before_input"] == int(sends_input)""")
> p.write_text(s,encoding="utf8")
> '@ | .\.venv\Scripts\python.exe -
> .\.venv\Scripts\python.exe -m pytest -q -o addopts= tests/test_ui_tasks.py`
>
> </details>
</details>

你的理解基本对：**角色在操作时，程序应该继续看画面；模型在思考时，本地规则也应该继续工作。** 有因果关系的步骤才需要等。比如点了宝箱，要等点击之后的新画面，才能判断箱子有没有打开。

这轮已经改了三处：

- **视觉和操作分开运行。** 鼠标移动或按键执行较慢时，视觉仍会处理新帧。动作端只取最新识别结果，不会在恢复后补做一串过时操作。[视觉与动作循环](./autogame/server/hub.py:510)
- **动作结果用新画面确认。** 执行器发出操作后，程序会跳过动作完成前已收到的帧。上一张图里的宝箱、按钮或拾取提示，不会被当作这次操作成功的证据。[动作循环](./autogame/server/hub.py:548)
- **本地规则可以在模型请求期间生效。** 小模型或云端规划器还没回复时，已经教过的规则仍可触发。停止或急停会使旧请求失效，迟到的建议不能重新加入动作队列。[模型裁决器](./autogame/decision/arbiter.py)

我用测试故意卡住第一个动作，验证了后面两帧仍能完成识别；也验证了暂停前发出的模型请求，即使后来才返回，也不会触发旧动作。全量测试跑过 **1048 项通过、1 项跳过**，随后针对并发、决策和端到端链路复跑 **80 项通过**。

这次验证了**慢动作不会堵住视觉**。已经发给硬件的长动作能多快中断，以及网页游戏里从危险提示出现到角色真正闪避需要多久，仍需实玩测量。

> 继续开发

<details><summary>15 previous messages</summary>

> 我会继续查“说停以后，正在执行的动作还会持续多久”，重点检查长按、鼠标轨迹和连按能否及时中断，并用可阻塞的模拟执行器验证。
>
> <details><summary>Ran 19 commands</summary>
>
> - Ran `rg -n 'stop_all|def (stop|panic|reset)|_on_mode_change' autogame/assistant/brain.py autogame/server/hub.py autogame/decision/fsm.py; rg -n 'panic|interrupt|burst|stop_all' tests/test_executor_hw.py tests/test_humanize.py tests/test_hardening.py`
> - Ran `Get-Content -Encoding utf8 autogame/executor/base.py | Select-Object -First 433`
> - Ran `rg -n 'class |def |sleep|delay\(' autogame/executor/pca9685.py autogame/executor/__init__.py firmware/rp2040/hid_bridge/hid_bridge.ino | Select-Object -First 130`
> - Ran `(Get-Content -Encoding utf8 autogame/executor/__init__.py)[23..48+58..89+112..187+279..338]; (Get-Content -Encoding utf8 autogame/executor/pca9685.py)[96..148]; rg -n '_sleep_until|_walk_path\(|_run_burst|burst_aborted|last_burst_count|_emit\(' tests | Select-Object -First 65; rg -n '_lock' autogame/executor/__init__.py`
> - Ran `Get-Content -Encoding utf8 firmware/rp2040/hid_bridge/hid_bridge.ino | Select-Object -Skip 85 -First 220; (Get-Content -Encoding utf8 autogame/executor/__init__.py)[151..180+287..306]; (Get-Content -Encoding utf8 tests/test_motion.py)[537..627]; rg -n '_sleep_until\('`
> - Ran `(Get-Content -Encoding utf8 tests/test_executor_hw.py)[0..180]; (Get-Content -Encoding utf8 autogame/executor/__init__.py)[151..180+282..334]; rg -n '_walk_path|_sleep_until|monkeypatch.*sleep|_set_servo|\.sent|\.journal' tests/test_executor_hw.py tests/test_humanize.py tests/test_agent.py | Select-Object -Last 33`
> - Ran `(Get-Content -Encoding utf8 autogame/executor/__init__.py)[150..181]; (Get-Content -Encoding utf8 tests/test_executor_hw.py)[122..176]; rg -n 'journal\[.*stop_all|stop_all.*journal|stop_all.*sent|\.execute\(Command\(op="stop_all"' tests | Select-Object -First 35; rg -n '_sleep_until' tests tools; rg -n 'def _ask\(' -A20 autogame/executor/__init__.py`
> - Ran `@'
> from pathlib import Path
> p=Path("autogame/executor/base.py")
> s=p.read_text(encoding="utf8").replace("def _sleep_until(deadline: float) -> None:",'''class _InputCancelled(Exception):
>     """正在执行的输入被 stop_all 作废。"""
>
>
> def _sleep_until(deadline: float, cancelled: threading.Event) -> None:''').replace("            time.sleep(left - _SPIN_S)", "            if cancelled.wait(left - _SPIN_S):\n                raise _InputCancelled")
> s=s.replace("        self._panic = threading.Event()",'''        self._panic = threading.Event()
>         self._action_lock = threading.Lock()
>         self._output_lock = threading.RLock()
>         self._cancel = threading.Event()
>         self._active_cancel = self._cancel''')
> i=s.index("        self._panic.set()",s.index("    def panic("))
> j=s.index("        log.warning(",i)
> s=s[:i]+'''        self._release_all(panic=True)
> '''+s[j:]
> s=s.replace("        self._panic.clear()\n", "        with self._output_lock:\n            self._panic.clear()\n",1)
> i=s.index("        if self._panic.is_set() and cmd.op")
> j=s.index("        if cmd.op != \"stop_all\" and self.action_gate",i)
> s=s[:i]+'''        if cmd.op == "stop_all":
>             return self._release_all(panic=False)
>         with self._output_lock:
>             token = [REDACTED_SECRET]
>             if self.panicked:
>                 self.dropped += 1
>                 return False
>         with self._action_lock:
>             self._active_cancel = token
>             try:
>                 self._check_cancelled()
>                 return self._execute_action(cmd)
>             except _InputCancelled:
>                 self.dropped += 1
>                 self.cursor = None
>                 return False
>
>     def _release_all(self, *, panic: bool) -> bool:
>         # 松手和一次物理写入互斥，无需等待轨迹、按住时间或连按间隔。
>         with self._output_lock:
>             self._cancel.set()
>             self._cancel = threading.Event()
>             if panic:
>                 self._panic.set()
>             try:
>                 stop = Command(op="stop_all")
>                 self._emit(stop, bypass=True)
>             except Exception:
>                 log.exception("松开输入失败")
>                 return False
>             if not panic:
>                 self._record(stop, path_len=0, press_ms=0, burst=1)
>             return True
>
>     def _check_cancelled(self) -> None:
>         if self._active_cancel.is_set():
>             raise _InputCancelled
>
>     def _write_input(self, write, *args, **kwargs):
>         with self._output_lock:
>             self._check_cancelled()
>             return write(*args, **kwargs)
>
>     def _wait_input(self, seconds: float) -> None:
>         if self._active_cancel.wait(max(0.0, seconds)):
>             raise _InputCancelled
>
>     def _execute_action(self, cmd: Command) -> bool:
> '''+s[j:]
> s=s.replace('if cmd.op != "stop_all" and self.action_gate is not None \\\n                and not self.action_gate():','if self.action_gate is not None and not self.action_gate():')
> i=s.index('        if cmd.op != "stop_all":',s.index('    def _execute_action'))
> j=s.index('        # 鼠标类',i)
> s=s[:i]+"\n".join(line[4:] for line in s[i:j].splitlines()[1:])+"\n        self._check_cancelled()\n"+s[j:]
> i=s.index('        except Exception:',s.index('            self._emit(cmd)'))
> s=s[:i]+'''        except _InputCancelled:
>             if plan is not None:
>                 self.burst_aborted += 1
>             raise
> '''+s[i:]
> s=s.replace("        self.sent += 1\n        if self.last_path:", "        if self.last_path:",1)
> i=s.index("        with self._lock:",s.index("self.cursor = (self.last_path[-1].x"))
> s=s[:i]+'''        self._record(cmd, len(self.last_path), self.click_press_ms, burst)
>         return True
>
>     def _record(self, cmd: Command, path_len: int, press_ms: int, burst: int) -> None:
> '''+s[i:]
> i=s.index("    def _record(")
> s=s[:i]+s[i:].replace("        with self._lock:\n", "        with self._lock:\n            self.sent += 1\n",1).replace('"path": len(self.last_path)', '"path": path_len',1).replace('"press_ms": self.click_press_ms','"press_ms": press_ms',1).replace("        return True\n\n    # ------------- 连按", "\n    # ------------- 连按",1)
> s=s.replace("_sleep_until(now)", "_sleep_until(now, self._active_cancel)")
> i=s.index("        # 收尾停顿")
> j=s.index("    # ------------- 人类化",i)
> s=s[:i]+'''        self._wait_input(plan.tail_s)
>
> '''+s[j:]
> p.write_text(s,encoding="utf8")
> p=Path("autogame/executor/__init__.py")
> s=p.read_text(encoding="utf8")
> a=s.index('        self._ser.write(',s.index('    def _write('))
> b=s.index('        if not ack:',a)
> s=s[:a]+'''        line_out = (json.dumps(payload, separators=(",", ":")) + "\\n").encode("utf-8")
>         if payload["op"] == "stop_all":
>             self._ser.write(line_out)
>         else:
>             self._write_input(self._ser.write, line_out)
> '''+s[b:]
> s=s.replace('time.sleep(p.dt)','self._wait_input(p.dt)').replace('time.sleep(last.dt)','self._wait_input(last.dt)').replace('time.sleep(self.click_hover_ms / 1000.0)','self._wait_input(self.click_hover_ms / 1000.0)').replace('time.sleep(hold)','self._wait_input(hold)').replace('time.sleep(max(0.01, self.click_press_ms / 1000.0))','self._wait_input(max(0.01, self.click_press_ms / 1000.0))')
> i=s.index('    def _emit(',s.index('class RPi5HidgExecutor'))
> j=s.index('        elif cmd.op == "stop_all":',i)
> s=s[:i]+s[i:j].replace('self._kb.write(', 'self._write_input(self._kb.write, ').replace('self._ms.write(', 'self._write_input(self._ms.write, ')+s[j:]
> i=s.index('    def _mouse_abs')
> s=s[:i]+s[i:].replace('self._ms.write(build_abs_mouse_report','self._write_input(self._ms.write, build_abs_mouse_report',1)
> p.write_text(s,encoding="utf8")
> '@ | .\.venv\Scripts\python.exe -
> .\.venv\Scripts\python.exe -m compileall -q autogame/executor
> rg -n 'class _Input|def _execute_action|stop_all|_sleep_until' autogame/executor/base.py | Select-Object -First 14`
> - Ran `(Get-Content -Encoding utf8 firmware/rp2040/hid_bridge/hid_bridge.ino)[182..320]; Get-Content -Encoding utf8 tests/test_firmware_protocol.py -TotalCount 185; rg -n 'def _act\(' -A15 autogame/decision/fsm.py; (Get-Content -Encoding utf8 autogame/executor/base.py)[220..289]; Get-Command pio,platformio,arduino-cli -ErrorAction SilentlyContinue | Select-Object Name`
> - Ran `@'
> from pathlib import Path
> p=Path("autogame/executor/base.py")
> s=p.read_text(encoding="utf8").replace('''        if self.last_path:
>             self.cursor = (self.last_path[-1].x, self.last_path[-1].y)
>         self._record(cmd, len(self.last_path), self.click_press_ms, burst)''','''        with self._output_lock:
>             self._check_cancelled()
>             if self.last_path:
>                 self.cursor = (self.last_path[-1].x, self.last_path[-1].y)
>             self._record(cmd, len(self.last_path), self.click_press_ms, burst)''')
> p.write_text(s,encoding="utf8")
> p=Path("autogame/executor/pca9685.py")
> s=p.read_text(encoding="utf8").replace('        self._bus.set_pulse(int(m["ch"]), pulse)','''        self._bus.set_pulse(int(m["ch"]), pulse)
>         if down:
>             self._pressed.add(name)
>         else:
>             self._pressed.discard(name)''')
> i=s.index("    def _emit(self")
> j=s.index('        elif cmd.op == "stop_all":',i)
> s=s[:i]+s[i:j].replace('self._set_servo(name, down=', 'self._write_input(self._set_servo, name, down=').replace('            self._pressed.add(name)\n','').replace('            self._pressed.discard(name)\n','').replace('time.sleep(', 'self._wait_input(')+s[j:]
> p.write_text(s,encoding="utf8")
> '@ | .\.venv\Scripts\python.exe -
> .\.venv\Scripts\python.exe -m pytest -q -o addopts= tests/test_executor_hw.py tests/test_motion.py tests/test_humanize.py tests/test_assistant.py tests/test_new_features.py`
> - Ran `(Get-Content -Encoding utf8 autogame/executor/__init__.py)[85..102]; (Get-Content -Encoding utf8 autogame/executor/pca9685.py)[110..155]; rg -n 'supports_burst|def _emit\(' -g '*.py' | Select-Object -First 70; rg -n 'hold_ms:|hover_ms:' autogame/config.py autogame/protocol.py; git diff --stat -- autogame/executor`
> - Ran `(Get-Content -Encoding utf8 autogame/assistant/brain.py)[505..550]; (Get-Content -Encoding utf8 autogame/executor/base.py)[158..242]; (Get-Content -Encoding utf8 autogame/decision/fsm.py)[1326..1346]; rg -n 'class _MockBus|self\..*=.*\[' -A12 autogame/executor/pca9685.py | Select-Object -Last 15; (Get-Content -Encoding utf8 tests/test_executor_hw.py)[131..159]`
> - Ran `rg -n 'VERSION|delay|watchdog|loop\(' tests/test_firmware_protocol.py; Get-Content -Encoding utf8 firmware/rp2040/README.md -TotalCount 30; Get-Content firmware/rp2040/platformio.ini; rg -n 'mash|_pressed' tests/test_misc.py tests/test_new_features.py | Select-Object -First 18`
> - Ran `@'
>
>
> def test_hid_long_key_hold_wakes_on_stop(monkeypatch):
>     import threading
>     from concurrent.futures import ThreadPoolExecutor
>
>     kb, ms = _FakeHidg(), _FakeHidg()
>     monkeypatch.setattr("builtins.open", lambda path, *a, **kw: kb if "hidg0" in str(path) else ms)
>     ex = RPi5HidgExecutor(ExecutorConfig(backend="rpi5_hidg"))
>     holding = threading.Event()
>     wait = ex._wait_input
>
>     def wait_for_release(seconds):
>         holding.set()
>         wait(seconds)
>
>     monkeypatch.setattr(ex, "_wait_input", wait_for_release)
>     with ThreadPoolExecutor(max_workers=2) as pool:
>         action = pool.submit(ex.execute, Command(op="key_tap", key="w", hold_ms=5000))
>         assert holding.wait(2)
>         assert pool.submit(ex.execute, Command(op="stop_all")).result(timeout=1)
>         assert action.result(timeout=1) is False
>     assert kb.written == [build_keyboard_report(0x1a), build_keyboard_report()]
>     assert [entry["op"] for entry in ex.journal] == ["stop_all"]
>
>
> def test_rp2040_old_click_cannot_resume_after_panic_reset(fake_serial_module, monkeypatch):
>     import threading
>     from concurrent.futures import ThreadPoolExecutor
>     from autogame.executor import RP2040Executor
>
>     cfg = ExecutorConfig(backend="rp2040", serial_port="FAKE")
>     ex = RP2040Executor(cfg)
>     entered, resume = threading.Event(), threading.Event()
>
>     def interrupt_in_hover(seconds):
>         entered.set()
>         assert resume.wait(2)
>
>     monkeypatch.setattr(ex, "_wait_input", interrupt_in_hover)
>     with ThreadPoolExecutor(max_workers=1) as pool:
>         action = pool.submit(ex.execute, Command(op="mouse_click", x=15, y=20))
>         try:
>             assert entered.wait(1)
>             ex.panic()
>             ex.reset()
>         finally:
>             resume.set()
>         assert action.result(timeout=1) is False
>     assert json.loads(ex._ser.lines[-1])["op"] == "stop_all"
>     assert not any(json.loads(line)["op"] == "mouse_click" for line in ex._ser.lines)
>     assert ex.execute(Command(op="key_tap", key="a", hold_ms=50))
>
>
> def test_servo_tap_is_released_by_stop(monkeypatch):
>     import threading
>     from concurrent.futures import ThreadPoolExecutor
>     from autogame.executor.pca9685 import Pca9685Executor
>
>     cfg = ExecutorConfig(backend="pca9685", pca9685_mock=True,
>                          servo_map={"w": {"ch": 3, "down": 90, "up": 0}})
>     ex = Pca9685Executor(cfg)
>     holding = threading.Event()
>     wait = ex._wait_input
>
>     def wait_for_release(seconds):
>         holding.set()
>         wait(seconds)
>
>     monkeypatch.setattr(ex, "_wait_input", wait_for_release)
>     with ThreadPoolExecutor(max_workers=2) as pool:
>         action = pool.submit(ex.execute, Command(op="key_tap", key="w", hold_ms=5000))
>         assert holding.wait(2)
>         assert pool.submit(ex.execute, Command(op="stop_all")).result(timeout=1)
>         assert action.result(timeout=1) is False
>     assert ex._bus.pulses == [(3, 1500.0), (3, 500.0)]
>     assert not ex._pressed
> '@ | Add-Content -Encoding utf8 tests/test_executor_hw.py
> .\.venv\Scripts\python.exe -m pytest -q -o addopts= tests/test_executor_hw.py`
> - Ran `rg -n 'src_dir|pio run|firmware/rp2040' .github firmware scripts | Select-Object -First 25; Get-Command g++,clang++,cl -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source; (Get-Content -Encoding utf8 firmware/rp2040/hid_bridge/hid_bridge.ino)[0..80]`
> - Ran `@'
> from pathlib import Path
> p=Path("autogame/executor/base.py")
> s=p.read_text(encoding="utf8")
> s=s.replace('''                self.burst_aborted += 1
>                 return
>             sub =''','''                raise _InputCancelled
>             sub =''')
> p.write_text(s,encoding="utf8")
> '@ | .\.venv\Scripts\python.exe -
> @'
>
>
> def test_stop_wakes_a_burst_before_its_next_tap(monkeypatch):
>     import threading
>     from concurrent.futures import ThreadPoolExecutor
>     from autogame.executor import base
>     from autogame.motion import MashPlan, MashTap
>     from autogame.protocol import Command
>
>     ex = _burst_exec()
>     plan = MashPlan(first_hold_ms=20, taps=[MashTap(wait_s=5, hold_ms=20)], tail_s=0)
>     monkeypatch.setattr(ex, "_plan_mash", lambda cmd: plan)
>     waiting = threading.Event()
>     sleep_until = base._sleep_until
>
>     def wait(deadline, cancelled):
>         waiting.set()
>         sleep_until(deadline, cancelled)
>
>     monkeypatch.setattr(base, "_sleep_until", wait)
>     with ThreadPoolExecutor(max_workers=2) as pool:
>         burst = pool.submit(ex.execute, Command(op="key_tap", key="1"))
>         assert waiting.wait(1)
>         assert pool.submit(ex.execute, Command(op="stop_all")).result(timeout=1)
>         assert burst.result(timeout=1) is False
>     assert ex.burst_aborted == 1 and ex.burst_taps == 0
> '@ | Add-Content -Encoding utf8 tests/test_motion.py
> rg -n 'class Mash(Tap|Plan)|class .*Tap' -A16 autogame/motion.py
> .\.venv\Scripts\python.exe -m pytest -q -o addopts= tests/test_motion.py -k 'stop_wakes or gate_closes'`
> - Ran `$p='tests/test_motion.py'
> $s=[IO.File]::ReadAllText((Resolve-Path $p)).Replace('MashPlan, MashTap','MashPlan, Tap').Replace('taps=[MashTap(wait_s=5','taps=[Tap(wait_s=5')
> [IO.File]::WriteAllText((Resolve-Path $p),$s)
> .\.venv\Scripts\python.exe -m pytest -q -rs --cov-fail-under=78`
> - Ran `rg -n 'time\.' autogame/executor/__init__.py; git diff --check; git diff -- autogame/executor/__init__.py | Select-Object -Last 41; rg -n 'concurrent|ThreadPool|timer|stop_all' tests/test_motion.py | Select-Object -Last 12; Get-Content -Encoding utf8 autogame/executor/__init__.py -TotalCount 25`
> - Ran `@'
> from time import perf_counter
> from threading import Event
> from concurrent.futures import ThreadPoolExecutor
> from unittest.mock import patch
> from statistics import median
> from autogame.executor import RPi5HidgExecutor
> from autogame.config import ExecutorConfig
> from autogame.protocol import Command
>
> class Device:
>     def __init__(self):
>         self.down = Event()
>         self.released = 0.0
>     def write(self, report):
>         if any(report):
>             self.down.set()
>         else:
>             self.released = perf_counter()
>         return len(report)
>     def close(self): pass
>
> cfg=ExecutorConfig(backend="rpi5_hidg", min_action_interval_ms=0,max_actions_per_sec=1000)
> cfg.mash.enabled=False
> kb, mouse=Device(),Device()
> with patch("builtins.open", side_effect=lambda p,*a,**k: kb if "hidg0" in str(p) else mouse):
>     ex=RPi5HidgExecutor(cfg)
> times=[]
> with ThreadPoolExecutor(max_workers=1) as pool:
>     for _ in range(40):
>         kb.down.clear()
>         action=pool.submit(ex.execute,Command(op="key_tap",key="w",hold_ms=5000))
>         assert kb.down.wait(1)
>         start=perf_counter()
>         assert ex.execute(Command(op="stop_all"))
>         assert action.result(1) is False
>         times.append((kb.released-start)*1000)
> print("n=40 mock stop entry -> simulated HID release write (ms): median=%.3f p95=%.3f max=%.3f"%(median(times),sorted(times)[37],max(times)))
> '@ | .\.venv\Scripts\python.exe -`
>
> </details>
>
> 已用模拟 HID、串口和舵机验证：5 秒长按可以被提前释放；鼠标悬停时急停，即使马上恢复，旧点击也不会补发。还查到一个硬件边界：现有 RP2040 固件在板内延时期间不能读取串口，所以已经交给板子的长按，仍可能等到延时结束才响应停止。
>
> <details><summary>Ran 18 commands</summary>
>
> - Ran `rg -n '急停|stop_all' README.md | Select-Object -First 15; rg -n '\b(abc|random|threading|time)\b' autogame/executor/__init__.py; rg -n 'time\.sleep|executor\.time|_sleep_until' tests | Select-Object -First 20`
> - Ran `@'
> from pathlib import Path
> p=Path("autogame/executor/__init__.py")
> s=p.read_text(encoding="utf8").replace('import time\n','')
> s=s.replace('''            self._kb.write(build_keyboard_report())
>             self._ms.write(build_abs_mouse_report(0, 0, self.cfg.screen_w, self.cfg.screen_h))''','''            try:
>                 self._kb.write(build_keyboard_report())
>             finally:
>                 self._ms.write(build_abs_mouse_report(0, 0, self.cfg.screen_w, self.cfg.screen_h))''')
> p.write_text(s,encoding="utf8")
> p=Path("autogame/executor/pca9685.py")
> s=p.read_text(encoding="utf8").replace('''            for name in list(self._pressed):
>                 self._set_servo(name, down=False)
>             self._pressed.clear()''','''            errors = []
>             for name in tuple(self._pressed):
>                 try:
>                     self._set_servo(name, down=False)
>                 except Exception as exc:
>                     errors.append(f"{name}: {exc}")
>             if errors:
>                 raise RuntimeError("部分舵机未能释放：" + "，".join(errors))''')
> p.write_text(s,encoding="utf8")
> p=Path("README.md")
> s=p.read_text(encoding="utf8").replace('执行器立即停止一切输出。','执行器取消本轮尚未发出的输入，并优先发送松开命令。主机侧的长按、轨迹等待和连按可被唤醒；复位后旧动作不会续发。RP2040 固件 1.1.0 的板内按压使用阻塞延时，已下发的按键最长可占用 2 秒，鼠标按压最长 500 毫秒，之后固件才读取停止命令。')
> p.write_text(s,encoding="utf8")
> '@ | .\.venv\Scripts\python.exe -
> @'
>
>
> def test_hid_stop_still_releases_mouse_if_keyboard_write_fails(monkeypatch):
>     kb, ms = _FakeHidg(), _FakeHidg()
>     monkeypatch.setattr("builtins.open", lambda path, *a, **kw: kb if "hidg0" in str(path) else ms)
>     ex = RPi5HidgExecutor(ExecutorConfig(backend="rpi5_hidg"))
>
>     def disconnected(_data):
>         raise OSError("keyboard offline")
>
>     monkeypatch.setattr(kb, "write", disconnected)
>     assert ex.execute(Command(op="stop_all")) is False
>     assert ms.written == [bytes(6)]
>
>
> def test_servo_partial_release_keeps_failed_channel_for_retry(monkeypatch):
>     from autogame.executor.pca9685 import Pca9685Executor
>
>     cfg = ExecutorConfig(backend="pca9685", pca9685_mock=True,
>                          servo_map={"a": {"ch": 1, "down": 90, "up": 0},
>                                     "w": {"ch": 2, "down": 90, "up": 0}})
>     ex = Pca9685Executor(cfg)
>     assert ex.execute(Command(op="key_down", key="a"))
>     assert ex.execute(Command(op="key_down", key="w"))
>     write = ex._bus.set_pulse
>
>     def release(channel, pulse):
>         if channel == 1:
>             raise OSError("I2C write failed")
>         write(channel, pulse)
>
>     monkeypatch.setattr(ex._bus, "set_pulse", release)
>     assert not ex.execute(Command(op="stop_all"))
>     assert ex._pressed == {"a"}
>     assert (2, 500.0) in ex._bus.pulses
>     monkeypatch.setattr(ex._bus, "set_pulse", write)
>     assert ex.execute(Command(op="stop_all"))
>     assert not ex._pressed
> '@ | Add-Content -Encoding utf8 tests/test_executor_hw.py
> .\.venv\Scripts\python.exe -m pytest -q -o addopts= tests/test_executor_hw.py tests/test_motion.py`
> - Ran `@'
> from pathlib import Path
> p=Path("autogame/executor/base.py")
> s=p.read_text(encoding="utf8").replace('            self._cancel = threading.Event()\n            if panic:', '            self._cancel = threading.Event()\n            self.cursor = None\n            if panic:')
> p.write_text(s,encoding="utf8")
> '@ | .\.venv\Scripts\python.exe -
> @'
>
>
> def test_stop_invalidates_commands_already_waiting_for_the_executor(monkeypatch):
>     import threading
>     from concurrent.futures import ThreadPoolExecutor
>     from autogame.executor import DryRunExecutor
>
>     ex = DryRunExecutor(ExecutorConfig())
>     waiting = threading.Event()
>     resume = threading.Event()
>
>     class DelayedAdmission:
>         def __enter__(self):
>             waiting.set()
>             assert resume.wait(2)
>
>         def __exit__(self, *args):
>             pass
>
>     monkeypatch.setattr(ex, "_action_lock", DelayedAdmission())
>     with ThreadPoolExecutor(max_workers=1) as pool:
>         queued = pool.submit(ex.execute, Command(op="key_down", key="w"))
>         try:
>             assert waiting.wait(1)
>             assert ex.execute(Command(op="stop_all"))
>         finally:
>             resume.set()
>         assert queued.result(timeout=1) is False
>     assert [entry["op"] for entry in ex.journal] == ["stop_all"]
>     assert ex.execute(Command(op="key_down", key="a"))
> '@ | Add-Content -Encoding utf8 tests/test_executor_hw.py
> .\.venv\Scripts\python.exe -m pytest -q -o addopts= tests/test_executor_hw.py tests/test_motion.py tests/test_assistant.py
> git diff --check`
> - Ran `Get-Content -Encoding utf8 tests/test_stuck_e2e.py -TotalCount 140; (Get-Content -Encoding utf8 tests/conftest.py)[0..135]; rg -n 'def apply_journal|stop_all|def step|walk_speed' autogame/sim/scene.py`
> - Ran `$env:PYTHONIOENCODING='utf-8'
> @'
> import runpy, os, random
> os.environ["AUTOGAME_HUMANIZE"]="0"
> t=runpy.run_path("tests/test_stuck_e2e.py")
> for seed in range(20):
>  random.seed(seed)
>  w,e,ex,st,tick=t["_rig"]()
>  for _ in range(12): tick()
>  w.walk_speed=260.; w.pillars.append(t["SimPillar"](0,60,"gold"))
>  for _ in range(12): tick()
>  if w.picked<1:
>   print("FAIL",seed,[(a["event"],a.get("reason"),a.get("target")) for a in e.events[-45:]], w.char_wx,w.char_wy);break
> else: print("20 simulations passed")
> '@ | .\.venv\Scripts\python.exe -`
> - Ran `(Get-Content -Encoding utf8 autogame/sim/scene.py)[116..168+230..267]; rg -n 'jitter|Random\(|randint|random\.' autogame/decision/fsm.py autogame/decision/recovery.py | Select-Object -First 38`
> - Ran `(Get-Content -Encoding utf8 autogame/sim/scene.py)[89..123+238..272]; rg -n 'stop_all|waypoint' tests/test_sim* tests/test_stuck_e2e.py`
> - Ran `rg -n 'def (render|tick|_advance|_try_pickup)' -A12 autogame/sim/scene.py; rg -n 'def _pick_stop|pick_stop' -A16 autogame/decision/fsm.py`
> - Ran `rg -n 'recovery_done|_check_recovery|frozen_since|frozen_window|recovery_start|_frozen|_recovery\(' autogame/decision/fsm.py autogame/decision/recovery.py; (Get-Content -Encoding utf8 autogame/sim/scene.py)[226..244]; rg -n 'time\.monotonic' autogame/sim/scene.py`
> - Ran `@'
> from pathlib import Path
> p=Path("tests/test_stuck_e2e.py")
> s=p.read_text(encoding="utf8").replace('        det.process(frame, state["ts"])\n        scene = det.process(frame, state["ts"] + 100)','        # 每张新画面只检测一次，让防卡死监控拿到相邻帧的真实差异。\n        scene = det.process(frame, state["ts"])')
> p.write_text(s,encoding="utf8")
> p=Path("autogame/sim/scene.py")
> s=p.read_text(encoding="utf8").replace('        if op == "mouse_click":\n', '        if op == "stop_all":\n            self._keys_down.clear()\n        elif op == "mouse_click":\n',1)
> p.write_text(s,encoding="utf8")
> '@ | .\.venv\Scripts\python.exe -
> $env:PYTHONIOENCODING='utf-8'
> @'
> import runpy, os, random
> os.environ["AUTOGAME_HUMANIZE"]="0"
> case=runpy.run_path("tests/test_stuck_e2e.py")["test_stuck_world_recovers_and_resumes_picking"]
> for seed in (6,0,1,2,3,4,5,7,8,9):
>  random.seed(seed)
>  case()
> print("10 recovery simulations passed")
> '@ | .\.venv\Scripts\python.exe -`
> - Ran `(Get-Content -Encoding utf8 autogame/decision/fsm.py)[360..390+674..722+1665..1699]; (Get-Content -Encoding utf8 autogame/sim/scene.py)[226..235+106..119+299..326]; (Get-Content -Encoding utf8 autogame/decision/recovery.py)[145..174]`
> - Ran `(Get-Content -Encoding utf8 autogame/sim/scene.py)[226..238]; (Get-Content -Encoding utf8 autogame/decision/fsm.py)[693..720]; rg -n 'pickup_radius|class SimPillar' -A14 autogame/sim/scene.py | Select-Object -First 23; rg -n 'frame_delta' autogame/vision/detector.py | Select-Object -First 10`
> - Ran `rg -n 'class State\(' -A20 autogame/decision/fsm.py; (Get-Content -Encoding utf8 autogame/decision/recovery.py)[96..145]; (Get-Content -Encoding utf8 autogame/decision/fsm.py)[389..417+703..716]; rg -n 'def render|self._advance\(' autogame/sim/scene.py`
> - Ran `rg -n 'pickup_radius|char_wx =' autogame/sim/scene.py | Select-Object -First 9; (Get-Content -Encoding utf8 autogame/decision/recovery.py)[111..147]; (Get-Content -Encoding utf8 autogame/decision/fsm.py)[1761..1781]`
> - Ran `$env:PYTHONIOENCODING='utf-8'
> @'
> import runpy,os,random
> os.environ["AUTOGAME_HUMANIZE"]="0"
> r=runpy.run_path("tests/test_stuck_e2e.py");random.seed(6)
> w,e,ex,st,tick=r["_rig"]()
> for _ in range(12):tick()
> w.walk_speed=260;w.pillars.append(r["SimPillar"](0,60,"gold"))
> for n in range(16):
>  pos=(round(w.char_wx),round(w.char_wy),w.waypoint)
>  i=len(e.events);tick();print(n, pos,[(x["event"], x.get("x"), x.get("y"), x.get("reason")) for x in e.events[i:]],w.picked)
> '@ | .\.venv\Scripts\python.exe -`
> - Ran `rg -n 'def .*stop.*\(|def _tick_scan\(' autogame/decision/fsm.py; (Get-Content -Encoding utf8 autogame/decision/fsm.py)[1744..1782]; (Get-Content -Encoding utf8 autogame/decision/fsm.py)[641..665]; rg -n '_stop_for_pick|_stop_before_pick' autogame/decision/fsm.py`
> - Ran `@'
> from pathlib import Path
> p=Path("autogame/decision/fsm.py")
> s=p.read_text(encoding="utf8").replace('''                    self._exit_recovery(now)
>                 else:''','''                    self._exit_recovery(now)
>                     if scene.aframe is not None and not scene.pillars and self.cfg.stop_before_pick:
>                         # 提示先于光柱的连续帧确认出现。停掉旧探路航点，留在原处等下一帧。
>                         self._request_stop(scene)
>                         return
>                 else:''',1)
> s=s.replace('        self.monitor.note_progress(now, "recovery_done")','        self.monitor.reset(now)\n        self.monitor.note_progress(now, "recovery_done")')
> p.write_text(s,encoding="utf8")
> '@ | .\.venv\Scripts\python.exe -
> $env:PYTHONIOENCODING='utf-8'
> @'
> import runpy, os, random
> os.environ["AUTOGAME_HUMANIZE"]="0"
> case=runpy.run_path("tests/test_stuck_e2e.py")["test_stuck_world_recovers_and_resumes_picking"]
> for seed in range(20):
>  random.seed(seed)
>  case()
> print("20 recovery simulations passed")
> '@ | .\.venv\Scripts\python.exe -`
> - Ran `@'
>
>
> def test_simulated_stop_releases_held_movement_keys():
>     world = SimWorld(seed=3)
>     start = time.monotonic()
>     world.on_command("key_down", key="w")
>     world.tick(start + 0.1)
>     assert world.char_wy < 0
>     world.on_command("stop_all")
>     position = (world.char_wx, world.char_wy)
>     world.tick(start + 0.2)
>     assert (world.char_wx, world.char_wy) == position
> '@ | Add-Content -Encoding utf8 tests/test_stuck_e2e.py
> .\.venv\Scripts\python.exe -m pytest -q -o addopts= tests/test_stuck_e2e.py tests/test_autonomy.py`
>
> </details>
>
> 全量测试还暴露了一处脱困后的竞态：拾取提示已经出现，但光柱还差一帧确认，程序可能先发出探路点击。现在它会先停住旧航点、等下一帧确认，再决定是否拾取。我在用多组随机种子复测这个场景。
>
> <details><summary>Ran 2 commands</summary>
>
> - Ran `$env:PYTHONIOENCODING='utf-8'
> .\.venv\Scripts\python.exe -m pytest -q -rs --cov-fail-under=78 --cov-report=`
> - Ran `git diff --check
> git diff --numstat -- autogame/executor autogame/sim/scene.py tests/test_executor_hw.py tests/test_motion.py tests/test_stuck_e2e.py
> rg -n 'def _release_all|if scene.aframe is not None and not scene.pillars|一键急停' autogame/executor/base.py autogame/decision/fsm.py README.md`
>
> </details>
>
> 我再另外一个对话中在本机部署了一个 决策模型，加到当前程序中，然后弄完了我要直接拿网页游戏进行测试
>
> 我会先找到另一段对话里的部署结果，确认本机模型的地址、名称和请求格式，再接入现有决策层。接好后会发一次真实推理请求，并检查网页游戏测试还缺什么。
>
> <details><summary>Called 2 tools</summary>
>
> Tool call
>
> Tool: list_threads
> Status: completed
>
> Tool call
>
> Tool: read_thread
> Status: completed
>
> </details>
>
> Context compaction
>
> Source: automatic
> Status: completed
>
> <details><summary>Ran 2 commands</summary>
>
> Tool call
>
> Tool: read_thread
> Status: completed
>
> - Ran `Get-ChildItem -Name
> rg -n 'laya|ollama|local_model|base_url' config.yaml autogame/decision/arbiter.py autogame/decision/llm_client.py`
>
> - Ran `$d=Join-Path $env:LOCALAPPDATA ChineseDecisionUnified08B
> Get-ChildItem $d -Name
> Get-ChildItem "$d/upstream" -Name
> Get-Content "$d/start.ps1"
> Get-Content autogame/decision/arbiter.py | Select-Object -Skip 390 -First 82
> rg -n 'browser|浏览器|网页游戏' README.md scripts run_agent.py | Select-Object -First 50`
>
> </details>
>
> 你准备先测哪款网页游戏？请发游戏网址，以及想让程序完成的第一个动作（例如“看到领取按钮就点击”）。我会先接好本机模型。
>
> <details><summary>Ran 5 commands</summary>
>
> - Ran `$d=Join-Path $env:LOCALAPPDATA ChineseDecisionUnified08B
> Get-Content "$d/serve_cpu.py"
> Get-ChildItem "$d/upstream/decision" -Name
> rg -n 'POST|candidate|决策选项|/decide|options' "$d/upstream/README.md" | Select-Object -First 45
> Get-Content autogame/decision/llm_client.py
> Get-Content autogame/config.py | Select-Object -Skip 530 -First 80
> Get-Content config.yaml | Select-Object -Skip 233 -First 23
> rg -n 'ctx\[|"actions"|catalog' autogame/decision/arbiter.py
> git status --short`
> - Ran `$d=Join-Path $env:LOCALAPPDATA ChineseDecisionUnified08B
> Get-Content "$d/upstream/README.md" | Select-Object -Skip 470 -First 96
> rg -n 'class ActionRegistry|def prompt_block' autogame
> Get-Content autogame/decision/arbiter.py | Select-Object -Skip 344 -First 50
> rg -n 'arbiter|laya|executor|capture' config.runtime.yaml
> rg -n 'dryrun|desktop|webgame|browser' run_agent.py autogame/executor README.md | Select-Object -First 35
> Get-NetTCPConnection -LocalPort 8011 -State Listen -ea SilentlyContinue | Select-Object LocalAddress`
> - Ran `Get-Content autogame/decision/actions.py | Select-Object -First 228
> rg -n 'runtime.yaml|def load_config' autogame/config.py run_server.py
> Get-Content config.runtime.yaml -TotalCount 45
> rg -n 'backend|input' run_server.py | Select-Object -First 30
> Get-ScheduledTask -TaskName ChineseDecisionUnified08B | Select-Object State
> Get-NetIPAddress -InterfaceIndex 14 -AddressFamily IPv4 | Select-Object IPAddress
> rg -n 'arbiter\.laya|laya\.provider|provider.*ollama' autogame web |Select-Object -First 60`
> - Ran `rg -n '\.laya|def _conf|self\._call' autogame
> Get-Content autogame/decision/arbiter.py | Select-Object -Skip 545 -First 44
> Get-NetIPAddress -AddressFamily IPv4 | Format-Table IPAddress,InterfaceAlias
> $d=Join-Path $env:LOCALAPPDATA ChineseDecisionUnified08B
> Get-ChildItem $d -Filter '*.log' | Foreach-Object { Get-Content $_.FullName -Tail 4 }
> rg -n 'FAILED|lastfailed' .pytest_cache/v/cache/lastfailed
> Get-Content .pytest_cache/v/cache/lastfailed -TotalCount 15
> Get-Content tests/test_arbiter.py -TotalCount 120`
> - Ran `Get-Content autogame/evolve.py |Select-Object -Skip 1104 -First 43
> Get-Content autogame/decision/arbiter.py |Select-Object -Skip 637 -First 22
> Get-Content autogame/decision/arbiter.py |Select-String 'now \+|def _emit'
> Get-Content run_agent.py -TotalCount 95
> git ls-files config.runtime.yaml
> Get-Content autogame/config.py |Select-Object -Skip 1400 -First 60
> rg -n 'getattr\(.*laya|\["laya"\]' autogame`
>
> </details>
>
> 找到了本机的 `chinese-decision-unified-0.8b`。它通过 `/v1/decide` 给候选动作打分，现有程序用的是聊天接口。我会把当前画面里可用的动作交给它选择，保留原有的置信度检查和 DeepSeek 升级路径。
>
> <details><summary>Edited 8 files, ran 11 commands</summary>
>
> - Wrote `./autogame/config.py` (+10 -1)
> - Wrote `./autogame/decision/arbiter.py` (+15 -3)
> - Wrote `./autogame/decision/llm_client.py` (+25 -0)
> - Wrote `./autogame/evolve.py` (+3 -1)
> - Wrote `./config.runtime.yaml` (+7 -0)
> - Ran `rg -n 'import .*field_validator|def .*runtime' autogame/config.py
> Get-Content autogame/decision/arbiter.py |Select-Object -Skip 100 -First 40
> Get-Content run_server.py |Select-String 'add_argument|load_config'
> Get-Content .pytest_cache/v/cache/lastfailed -TotalCount 15
> git diff --stat autogame/config.py
> python -c "from autogame.config import load_config; print(load_config('config.yaml').decision.arbiter.laya.model)"`
> - Ran `rg 'from pydantic|def _default_config' autogame/config.py run_server.py
> rg -n 'def test_farming_loop_full_stack|farming_loop_full' tests/test_e2e.py
> Get-Content tests/test_e2e.py |Select-String -Pattern 'def test_farming_loop_full_stack' -Context 0,78
> Get-Content autogame/config.py |Select-Object -Skip 1355 -First 25
> Get-Content web/settings.html |Select-Object -Skip 1256 -First 16`
> - Wrote `./autogame/config.py` (+1 -1)
> - Wrote `./web/settings.html` (+3 -1)
> - Ran `$env:PYTHONUTF8=1
> @'
> from autogame.config import load_config
> from autogame.decision.arbiter import Arbiter
> from autogame.decision.actions import ActionRegistry
> from autogame.decision.knowledge import KnowledgeBase
> from tempfile import TemporaryDirectory
> from pathlib import Path
> from time import monotonic
> cfg=load_config('config.yaml').decision.arbiter
> print(cfg.laya.provider,cfg.laya.model,flush=True)
> with TemporaryDirectory() as tmp:
>     arb=Arbiter(cfg,ActionRegistry(),KnowledgeBase(Path(tmp)))
>     for probe,intent in [({'in_game':True,'monsters':1},'攻击最近的怪物'),({'in_game':True,'aframe':True},'拾取脚下的掉落物')]:
>         now=monotonic()
>         call=arb._ask_laya(arb._context('',probe,now,'idle',8,intent),probe,now)
>         print(intent,call.action_id if call else None,round((monotonic()-now)*1000),'ms',flush=True)
> '@ | python -`
> - Ran `$env:PYTHONUTF8=1
> @'
> from autogame.config import load_config
> from autogame.decision.arbiter import Arbiter
> from autogame.decision.actions import ActionRegistry
> from autogame.decision.knowledge import KnowledgeBase
> from tempfile import TemporaryDirectory
> from pathlib import Path
> from time import monotonic
> cfg=load_config('config.yaml').decision.arbiter
> with TemporaryDirectory() as tmp:
>     arb=Arbiter(cfg,ActionRegistry(),KnowledgeBase(Path(tmp)))
>     for probe,intent in [({'in_game':True,'monsters':1},'攻击最近的怪物'),({'in_game':True,'aframe':True},'拾取脚下的掉落物')]:
>         now=monotonic()
>         call=arb._ask_laya(arb._context('',probe,now,'idle',8,intent),probe,now)
>         print(intent,call.action_id if call else None,round((monotonic()-now)*1000),'ms',flush=True)
> '@ | .\.venv\Scripts\python -`
> - Ran `Get-Content tests/test_e2e.py |Select-Object -First 110
> rg -n 'enforce|shadow|/api/control/start|--region|--host' README.md | Select-Object -First 20
> rg -n '模拟.*输入|软件.*输入|硬件.*输入|SendInput' README.md | Select-Object -First 25
> Get-Content run_server.py |Select-Object -Skip 42 -First 35`
> - Ran `Get-Content run_server.py |Select-Object -Skip 106 -First 85
> rg -n 'port:|backend: dryrun' config.yaml |Select-Object -First 10
> Get-NetTCPConnection -State Listen -LocalPort 8765 -ErrorAction SilentlyContinue |Format-Table LocalAddress,OwningProcess
> rg -n 'actions\b' autogame/decision/llm_client.py 
> Get-Content tests/test_e2e.py |Select-Object -Skip 108 -First 35`
> - Ran `$python=(Resolve-Path '.venv/Scripts/python.exe').Path
> if (!(Get-NetTCPConnection -State Listen -LocalPort 8766 -ea SilentlyContinue)) {
> Start-Process -FilePath $python -ArgumentList 'run_server.py --host 127.0.0.1 --port 8766' -WorkingDirectory (Get-Location).Path -WindowStyle Hidden -RedirectStandardError "$PWD/logs/webgame-test.err.log" -RedirectStandardOutput "$PWD/logs/webgame-test.out.log"
> }
> & $python -m pytest -q --no-cov tests/test_e2e.py::test_farming_loop_full_stack`
> - Wrote `./README.md` (+11 -0)
> - Wrote `./tests/test_arbiter.py` (+28 -0)
> - Ran `Get-Content logs/webgame-test.err.log -Tail 8
> (Invoke-WebRequest http://127.0.0.1:8766/settings -NoProxy).StatusCode
> rg -n 'get\("/api/config|def .*config' autogame/server/app.py |Select-Object -First 15
> git diff --check`
> - Ran `.\.venv\Scripts\python.exe -m pytest -q --no-cov tests/test_arbiter.py tests/test_evolve.py`
> - Ran `Get-Content autogame/server/app.py |Select-Object -Skip 329 -First 25
> Get-Content README.md |Select-Object -Skip 65 -First 10`
> - Ran `$r=Invoke-RestMethod http://127.0.0.1:8766/api/config -NoProxy
> $r.config.decision.arbiter.laya | Select-Object provider,model,base_url
> $r.config.executor.backend
> rg -n 'laya|LIVE_FIELDS|provider' autogame/server/settings.py |Select-Object -First 32`
>
> </details>
</details>

本机部署的 `chinese-decision-unified-0.8b` 已接入程序，网页游戏测试服务也已启动。可以直接打开[测试仪表盘](http://127.0.0.1:8766/)或[模型设置页](http://127.0.0.1:8766/settings)。

我用程序的决策层发了两次真实请求。输入是模拟的游戏状态，推理用的是你本机的模型。

| 输入状态和指令 | 模型选择 | 耗时 |
|---|---|---:|
| 视野内有一只怪，要求攻击最近的怪物 | `attack_nearest` | 2.38 秒 |
| 脚下出现拾取框，要求拾取掉落物 | `pickup` | 2.03 秒 |

**这台 PC 上，两次结果都选对了，但这个速度达不到每秒多次模型判断。** 当前程序把模型请求放在后台，等待期间 OpenCV 和已有规则继续运行。模型从当前可用动作中选择，遇到低置信度或没有合适动作时，会转给 DeepSeek 规划器。本次验证只调用了本机模型，DeepSeek 尚未联测。

**现在可以开始网页画面联调，真实点击还差游戏适配和输入设备。** 测试服务目前是 `shadow + dryrun`，可以记录模型建议和拟执行的操作。当前 Windows 采集代理只读屏，实玩点击需要接入项目支持的输入硬件。启动命令、采集区域和模式切换已写进[网页游戏验收说明](./README.md:62)。

模型接入相关的 80 项测试全部通过。此前全量回归中，模拟刷图闭环有一次失败，单独复测通过，稳定性仍需观察。

把**网页游戏的网址和你想教它的第一条操作**发给我，例如“看到领取按钮就点，领完等它消失”。下一步就能用这款游戏的真实画面验证识别、决策和响应速度。

> 现在足够直接本机运行然后 操控键盘和鼠标去玩一个网页游戏吗

**如果你想只用这一台 Windows 电脑，打开网页游戏，让程序直接操作本机键盘和鼠标，目前还做不到。**

现在已经能采集浏览器画面、用 OpenCV 识别，并让本机模型选择动作。缺的是最后一步：把“点击目标”或“按某个键”真正发到游戏窗口。当前测试服务用的是 `dryrun`，只记录准备执行的操作。切到 `enforce` 也仍然需要能实际发送输入的后端。

所以，**先在 PC 上验证网页游戏，不用等 RK3566**。下一步要补的是 Windows 本机键鼠执行器，再用一个游戏跑通最小闭环：**看到按钮 → 点击 → 从下一帧确认按钮消失**。这条链路跑通，才能确认程序确实在玩。像《火炬之光》那样的连续战斗，还要另外验证操作延迟和识别稳定性。

> 给我一个 能够快速开始和结束的方式，当我打开网页游戏在最前端的时候，我直接快捷键启动，当有问题的时候 快捷键结束

<details><summary>2 previous messages</summary>

> 我会先检查 Windows 采集代理、输入执行器和急停接口，用 brainstorming 技能梳理快捷键怎样绑定前台游戏窗口，以及停止时怎样释放按住的键。
>
> <details><summary>Ran a command</summary>
>
> - Ran `Get-Content C:/Users/seal/.codex/skills/brainstorming/SKILL.md -TotalCount 95
> rg -n 'hotkey|快捷键|RegisterHotKey|SendInput|panic|ws/agent' run_agent.py autogame/agent autogame/server/app.py autogame/server/hub.py |Select-Object -First 90
> Get-Content autogame/executor/base.py |Select-Object -First 310
> rg --files -g AGENTS.md`
>
> </details>
</details>

建议做成 **F8 开始，F9 急停**。你只需先启动一次本机助手，之后都在游戏窗口里操作。

- **F8 开始**：把网页游戏放到最前面，按 F8，助手绑定当前浏览器窗口，开始识别画面和操作键鼠。运行中再按 F8，仍然只运行一份。
- **F9 急停**：在任何窗口按 F9，都优先停止本机输入，取消排队动作，并松开程序按住的键和鼠标按钮。即使模型还在推理，稍后返回的结果也会作废。
- **切走自动停**：按 Alt+Tab 离开游戏窗口时也会停止。切回来后，由你再按 F8 开始。

目前项目已有急停逻辑，还需要补上 **Windows 全局快捷键和本机键鼠输出**，这两个键现在还未生效。按本次使用的 brainstorming 技能，需要先确认交互方案再实现。**就按 F8 开始、F9 急停、切走自动停来做，可以吗？**

> 行

<details><summary>3 previous messages</summary>

> 我会把 F8 和 F9 接到同一个 Windows 本机助手里，并验证急停能打断长按、切走窗口后不会继续输入。
>
> <details><summary>Edited 4 files, ran 9 commands</summary>
>
> - Ran `Get-Content autogame/agent/client.py -TotalCount 205
> Get-Content autogame/server/hub.py |Select-Object -Skip 1010 -First 60
> Get-Content autogame/executor/__init__.py -TotalCount 130
> Get-Content autogame/protocol.py |Select-String 'class Command' -Context 0,33
> Get-Content run_server.py | Select-Object -Skip 190 -First 85
> rg -n 'capture\.region|class .*Capture|class .*Frame|action_gate|assistant.mode|def _plan_mouse_path' autogame/agent autogame/server/hub.py autogame/executor/base.py
> Get-Content autogame/sim/scene.py | Select-String 'class SimCapture' -Context 0,24`
> - Ran `rg -n 'self\.fsm =|fsm.tick|pipeline\.|def .*frame|DecisionFSM\(' autogame/server/hub.py
> Get-Content autogame/agent/capture.py -TotalCount 75
> Get-Content autogame/decision/fsm.py |Select-String 'def __init__|def tick|def start|def stop|def panic' -Context 0,15 |Select-Object -First 100
> rg -n 'KEY|def _emit_path|def _.*path|abstractmethod' autogame/executor/base.py
> Get-Content autogame/server/hub.py |Select-Object -Skip 43 -First 90
> rg -n 'psutil|pywin32|pynput' requirements.txt
> Get-Content autogame/vision/pipeline.py |Select-String 'def '`
> - Ran `rg -n 'async def .*loop|def _.*scene|fsm\.step|loop\.run_in_executor' autogame/server/hub.py
> Get-Content autogame/executor/base.py |Select-Object -Skip 378 -First 66
> Get-Content autogame/server/hub.py |Select-Object -Skip 275 -First 65
> rg -n 'keycode|HID_KEY|KEY_MAP|KEYCODES' autogame
> Get-Content autogame/server/hub.py |Select-String 'async def decision_loop' -Context 0,78`
> - Ran `Get-Content autogame/executor/base.py |Select-Object -Skip 332 -First 45
> rg -n 'key ==|KEY_CODES|KEY_USAGE|VK_|keymap' autogame/executor/__init__.py
> Get-Content autogame/server/hub.py |Select-Object -Skip 512 -First 14
> rg -n 'current|profile' autogame/profile.py |Select-String 'active_profile_id|def load_profile'
> rg -n 'def _may_decide|def agent_player' autogame/server/hub.py -A 13
> rg -n 'monitor|profile' autogame/decision/fsm.py |Select-Object -First 15`
> - Ran `@'
> """Windows local input for one foreground browser session."""
> import ctypes
> from ctypes import wintypes as wt
> from pathlib import Path
>
> from .base import BaseExecutor, _InputCancelled
>
>
> class MouseInput(ctypes.Structure):
>     _fields_ = [("dx", wt.LONG), ("dy", wt.LONG), ("data", wt.DWORD),
>                 ("flags", wt.DWORD), ("time", wt.DWORD), ("extra", ctypes.c_size_t)]
>
>
> class KeyInput(ctypes.Structure):
>     _fields_ = [("vk", wt.WORD), ("scan", wt.WORD), ("flags", wt.DWORD),
>                 ("time", wt.DWORD), ("extra", ctypes.c_size_t)]
>
>
> class InputData(ctypes.Union):
>     _fields_ = [("mouse", MouseInput), ("key", KeyInput)]
>
>
> class Input(ctypes.Structure):
>     _fields_ = [("kind", wt.DWORD), ("data", InputData)]
>
>
> class Desktop:
>     def __init__(self):
>         self.user = ctypes.WinDLL("user32", use_last_error=True)
>         self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
>         self.user.GetForegroundWindow.restype = wt.HWND
>         self.user.GetAncestor.argtypes = [wt.HWND, wt.UINT]
>         self.user.GetAncestor.restype = wt.HWND
>         self.user.WindowFromPoint.argtypes = [wt.POINT]
>         self.user.WindowFromPoint.restype = wt.HWND
>         self.user.GetClientRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
>         self.user.ClientToScreen.argtypes = [wt.HWND, ctypes.POINTER(wt.POINT)]
>         self.user.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
>         self.kernel.OpenProcess.restype = wt.HANDLE
>         self.kernel.QueryFullProcessImageNameW.argtypes = [
>             wt.HANDLE, wt.DWORD, wt.LPWSTR, ctypes.POINTER(wt.DWORD)]
>         self.kernel.CloseHandle.argtypes = [wt.HANDLE]
>         self.user.SetThreadDpiAwarenessContext.argtypes = [wt.HANDLE]
>
>     def physical_pixels(self):
>         if not self.user.SetThreadDpiAwarenessContext(-4):
>             raise ctypes.WinError(ctypes.get_last_error())
>
>     def region(self, hwnd):
>         rect, point = wt.RECT(), wt.POINT()
>         if (self.user.GetForegroundWindow() == hwnd
>                 and self.user.GetClientRect(hwnd, ctypes.byref(rect))
>                 and self.user.ClientToScreen(hwnd, ctypes.byref(point))
>                 and rect.right > 0 and rect.bottom > 0):
>             return point.x, point.y, rect.right, rect.bottom
>         return None
>
>     def browser(self):
>         hwnd = self.user.GetForegroundWindow()
>         pid = wt.DWORD()
>         self.user.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
>         handle = self.kernel.OpenProcess(0x1000, False, pid.value)
>         if not handle:
>             return None
>         try:
>             buf = ctypes.create_unicode_buffer(32768)
>             length = wt.DWORD(len(buf))
>             if self.kernel.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(length)):
>                 if Path(buf.value).name.lower() in {
>                     "chrome.exe", "msedge.exe", "firefox.exe", "brave.exe",
>                     "vivaldi.exe", "opera.exe", "chromium.exe",
>                 }:
>                     return hwnd
>         finally:
>             self.kernel.CloseHandle(handle)
>         return None
>
>     def owns_point(self, hwnd, x, y):
>         child = self.user.WindowFromPoint(wt.POINT(x, y))
>         return self.user.GetAncestor(child, 2) == hwnd
>
>     def move(self, x, y):
>         if not self.user.SetCursorPos(x, y):
>             raise ctypes.WinError(ctypes.get_last_error())
>
>     def cursor(self):
>         point = wt.POINT()
>         if not self.user.GetCursorPos(ctypes.byref(point)):
>             raise ctypes.WinError(ctypes.get_last_error())
>         return point.x, point.y
>
>     def press(self, kind, code, down):
>         event = Input()
>         if kind == "key":
>             event.kind = 1
>             event.data.key.vk = code
>             event.data.key.flags = (0 if down else 2) | (1 if code in range(33, 47) else 0)
>         else:
>             event.data.mouse.flags = (2 if down else 4) if code == "left" else (8 if down else 16)
>         if self.user.SendInput(1, ctypes.byref(event), ctypes.sizeof(event)) != 1:
>             raise OSError("Windows 拒绝键鼠输入，请检查浏览器和助手的运行权限")
>
>
> def virtual_key(key):
>     name = (key or "").upper()
>     if len(name) == 1 and name.isascii() and name.isalnum():
>         return ord(name)
>     keys = {"ESC": 27, "ESCAPE": 27, "SPACE": 32, "ENTER": 13, "TAB": 9,
>             "SHIFT": 16, "CTRL": 17, "ALT": 18, "BACKSPACE": 8,
>             "LEFT": 37, "UP": 38, "RIGHT": 39, "DOWN": 40}
>     keys.update({f"F{i}": 111 + i for i in range(1, 13) if i not in (8, 9)})
>     if name not in keys:
>         raise ValueError(f"未支持的本机按键 {key!r}")
>     return keys[name]
>
>
> class WindowExecutor(BaseExecutor):
>     backend_name = "windows_local"
>
>     def __init__(self, cfg, desktop, hwnd, region, stopped):
>         super().__init__(cfg)
>         self.desktop, self.hwnd, self.region = desktop, hwnd, region
>         self.stopped = stopped
>         self.held = set()
>
>     def _check_window(self):
>         self.desktop.physical_pixels()
>         if self.stopped.is_set() or self.desktop.region(self.hwnd) != self.region:
>             self.stopped.set()
>             raise _InputCancelled
>
>     def _move(self, x, y):
>         self._check_window()
>         left, top, w, h = self.region
>         if not (0 <= x < w and 0 <= y < h and self.desktop.owns_point(self.hwnd, left+x, top+y)):
>             self.stopped.set()
>             raise _InputCancelled
>         self.desktop.move(left+x, top+y)
>
>     def _press(self, item):
>         self._check_window()
>         if item[0] == "mouse":
>             x, y = self.desktop.cursor()
>             left, top, w, h = self.region
>             if not (left <= x < left+w and top <= y < top+h and self.desktop.owns_point(self.hwnd, x, y)):
>                 self.stopped.set()
>                 raise _InputCancelled
>         self.desktop.press(*item, True)
>         self.held.add(item)
>
>     def _release(self, item):
>         if item in self.held:
>             self.desktop.press(*item, False)
>             self.held.remove(item)
>
>     def _emit(self, cmd, bypass=False):
>         if cmd.op == "stop_all":
>             errors = []
>             for item in tuple(self.held):
>                 try:
>                     self._release(item)
>                 except OSError as exc:
>                     errors.append(exc)
>             if errors:
>                 raise errors[0]
>             return
>         if cmd.op.startswith("mouse"):
>             self._walk_path(self.last_path, lambda x, y: self._write_input(self._move, x, y))
>             if not self.last_path and cmd.x is not None and cmd.y is not None:
>                 self._write_input(self._move, cmd.x, cmd.y)
>             if cmd.op == "mouse_move":
>                 return
>             self._wait_input(self.click_hover_ms / 1000)
>             item = ("mouse", cmd.button)
>             hold = self.click_press_ms
>         else:
>             item = ("key", virtual_key(cmd.key))
>             if cmd.op == "key_up":
>                 self._write_input(self._release, item)
>                 return
>             hold = cmd.hold_ms
>         self._write_input(self._press, item)
>         if cmd.op != "key_down":
>             self._wait_input(hold / 1000)
>             self._write_input(self._release, item)
> '@ | Set-Content autogame/executor/windows_local.py -Encoding utf8`
> - Ran `@'
> """F8 在当前浏览器开始，F9 全局急停。"""
> import argparse
> import asyncio
> import ctypes
> from ctypes import wintypes as wt
> import logging
> import os
> from pathlib import Path
> import sys
> import threading
> import time
>
> from autogame.config import load_config
> from autogame.executor.windows_local import Desktop, WindowExecutor
> from autogame.profile import active_profile_id, load_profile
>
> ROOT = Path(__file__).resolve().parent
> log = logging.getLogger("webgame")
>
>
> class Session:
>     def __init__(self, cfg, profile, desktop, hwnd, region):
>         self.cfg, self.profile = cfg, profile
>         self.stopped = threading.Event()
>         self.output = WindowExecutor(cfg.executor, desktop, hwnd, region, self.stopped)
>         self.thread = threading.Thread(target=self.run, name="webgame", daemon=True)
>
>     def stop(self):
>         self.stopped.set()
>         self.output.panic()
>
>     def run(self):
>         try:
>             asyncio.run(self.play())
>         except Exception:
>             log.exception("本轮游戏已停止")
>         finally:
>             self.stop()
>
>     async def play(self):
>         import cv2
>         from autogame.agent.capture import MsseCapture
>         from autogame.server.hub import Hub
>         from autogame.vision.pipeline import VisionPipeline
>
>         self.output.desktop.physical_pixels()
>         hub = Hub(self.cfg, self.output, VisionPipeline(self.cfg.vision))
>         hub.profile = self.profile
>         hub.bind_loop(asyncio.get_running_loop())
>         cap = MsseCapture(self.output.region)
>         decisions = asyncio.create_task(hub.decision_loop())
>         try:
>             if self.stopped.is_set():
>                 return
>             hub.control("start")
>             while not self.stopped.is_set():
>                 if decisions.done():
>                     decisions.result()
>                     break
>                 if self.output.desktop.region(self.output.hwnd) != self.output.region:
>                     break
>                 started = time.monotonic()
>                 ts = int(time.time() * 1000) & 0xffffffff
>                 frame = cap.grab()
>                 ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.cfg.capture.jpeg_quality])
>                 if ok and not self.stopped.is_set():
>                     hub.on_frame(buf.tobytes(), ts)
>                 await asyncio.sleep(max(0, 1 / self.cfg.capture.fps - (time.monotonic() - started)))
>         finally:
>             self.stop()
>             decisions.cancel()
>             await asyncio.gather(decisions, return_exceptions=True)
>             hub.fsm.arbiter.reset()
>             cap.close()
>
>
> def listen(cfg, profile):
>     desktop = Desktop()
>     desktop.physical_pixels()
>     user = desktop.user
>     msg = wt.MSG()
>     registered = []
>     session = None
>
>     def stop():
>         if session and not session.stopped.is_set():
>             session.stop()
>             log.info("已停止，可按 F8 重新开始")
>
>     # 系统前台切换事件保留瞬间切走又切回的情况。按键和鼠标每次输出还会再查窗口。
>     callback_type = ctypes.WINFUNCTYPE(None, wt.HANDLE, wt.DWORD, wt.HWND,
>                                        wt.LONG, wt.LONG, wt.DWORD, wt.DWORD)
>
>     @callback_type
>     def foreground_changed(hook, event, hwnd, obj, child, tid, timestamp):
>         if session and hwnd != session.output.hwnd:
>             stop()
>
>     user.SetWinEventHook.restype = wt.HANDLE
>     user.UnhookWinEvent.argtypes = [wt.HANDLE]
>     hook = user.SetWinEventHook(3, 3, None, foreground_changed, 0, 0, 0)
>     if not hook:
>         raise ctypes.WinError(ctypes.get_last_error())
>     try:
>         for vk in (0x78, 0x77):  # 先注册急停，再允许启动
>             if not user.RegisterHotKey(None, vk, 0x4000, vk):
>                 raise RuntimeError(f"F{vk-111} 已被占用，请关闭重复运行的助手或修改冲突快捷键")
>             registered.append(vk)
>         log.info("就绪。在游戏窗口按 F8 开始，F9 急停，Ctrl+C 退出助手。")
>         while True:
>             while user.PeekMessageW(ctypes.byref(msg), None, 0, 0, 1):
>                 if msg.message == 0x0312:  # WM_HOTKEY
>                     if msg.wParam == 0x78:
>                         stop()
>                     elif msg.wParam == 0x77 and (session is None or not session.thread.is_alive()):
>                         hwnd = desktop.browser()
>                         region = desktop.region(hwnd) if hwnd else None
>                         if region:
>                             session = Session(cfg, profile, desktop, hwnd, region)
>                             session.thread.start()
>                             log.info("开始采集浏览器区域 %s", region)
>                         else:
>                             log.info("请先把游戏浏览器切到最前面，再按 F8")
>                 else:
>                     user.TranslateMessage(ctypes.byref(msg))
>                     user.DispatchMessageW(ctypes.byref(msg))
>             if session and desktop.region(session.output.hwnd) != session.output.region:
>                 stop()
>             time.sleep(0.01)
>     finally:
>         stop()
>         if session:
>             session.thread.join(3)
>         for vk in registered:
>             user.UnregisterHotKey(None, vk)
>         user.UnhookWinEvent(hook)
>
>
> if __name__ == "__main__":
>     parser = argparse.ArgumentParser(description=__doc__)
>     parser.add_argument("--profile", help="使用指定游戏 profile，默认使用当前 profile")
>     args = parser.parse_args()
>     if sys.platform != "win32":
>         parser.error("本机快捷键模式需要 Windows")
>     os.chdir(ROOT)
>     logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
>     profile_id = args.profile or active_profile_id()
>     profile = load_profile(profile_id) if profile_id else None
>     try:
>         listen(load_config(ROOT / "config.yaml", profile=profile), profile)
>     except KeyboardInterrupt:
>         pass
> '@ | Set-Content run_webgame.py -Encoding utf8
> @'
> @echo off
> cd /d "%~dp0"
> ".venv\Scripts\python.exe" run_webgame.py %*
> if errorlevel 1 pause
> '@ | Set-Content start_webgame.cmd -Encoding ascii
> Get-Content autogame/agent/capture.py | Select-Object -Skip 38 -First 23
> rg -n 'arbiter *=|State.PANIC' autogame/decision/fsm.py |Select-Object -First 8
> .\.venv\Scripts\python.exe -c "from autogame.executor.windows_local import Desktop,Input; import ctypes; d=Desktop();d.physical_pixels();print('INPUT size',ctypes.sizeof(Input),'DPI ok')"`
> - Wrote `./README.md` (+4 -0)
> - Wrote `./autogame/agent/capture.py` (+4 -0)
> - Wrote `./run_webgame.py` (+10 -1)
> - Ran `@'
> import sys
> import threading
>
> import pytest
>
> from autogame.config import ExecutorConfig
> from autogame.executor.windows_local import WindowExecutor
> from autogame.protocol import Command
>
>
> class Desktop:
>     def __init__(self):
>         self.rect = (100, 120, 800, 600)
>         self.position = (0, 0)
>         self.events = []
>         self.pressed = threading.Event()
>
>     def physical_pixels(self):
>         pass
>
>     def region(self, hwnd):
>         return self.rect
>
>     def owns_point(self, hwnd, x, y):
>         return True
>
>     def cursor(self):
>         return self.position
>
>     def move(self, x, y):
>         self.position = (x, y)
>
>     def press(self, kind, code, down):
>         self.events.append((kind, code, down))
>         if down:
>             self.pressed.set()
>
>
> def executor():
>     desktop = Desktop()
>     return WindowExecutor(ExecutorConfig(), desktop, 1, desktop.rect, threading.Event()), desktop
>
>
> def test_panic_interrupts_long_press():
>     out, desktop = executor()
>     worker = threading.Thread(target=out.execute, args=(Command(op="key_tap", key="A", hold_ms=5000),))
>     worker.start()
>     assert desktop.pressed.wait(1)
>     out.panic()
>     worker.join(1)
>     assert not worker.is_alive()
>     assert desktop.events == [("key", 65, True), ("key", 65, False)]
>     assert not out.execute(Command(op="key_down", key="W"))
>
>
> def test_click_maps_client_pixels_and_focus_loss_blocks_next_action():
>     out, desktop = executor()
>     assert out.execute(Command(op="mouse_click", x=20, y=30))
>     assert desktop.position == (120, 150)
>     assert desktop.events == [("mouse", "left", True), ("mouse", "left", False)]
>     desktop.rect = None
>     assert not out.execute(Command(op="key_down", key="D"))
>     assert out.stopped.is_set()
>     assert len(desktop.events) == 2
>
>
> @pytest.mark.skipif(sys.platform != "win32", reason="Windows global hotkeys")
> def test_real_hotkeys_register_and_release_twice(monkeypatch):
>     import run_webgame
>
>     def exit_listener(_):
>         raise KeyboardInterrupt
>
>     monkeypatch.setattr(run_webgame.time, "sleep", exit_listener)
>     for _ in range(2):
>         with pytest.raises(KeyboardInterrupt):
>             run_webgame.listen(None, None)
> '@ | Set-Content tests/test_webgame_hotkeys.py -Encoding utf8
> .\.venv\Scripts\python.exe -m pytest --no-cov -q tests/test_webgame_hotkeys.py tests/test_executor_hw.py tests/test_arbiter.py`
> - Ran `Get-Content autogame/server/hub.py |Select-Object -Skip 585 -First 86
> Get-Content autogame/server/hub.py |Select-Object -Skip 366 -First 40
> rg -n 'max_detect_width|resize|scale' autogame/vision/pipeline.py
> Get-Content autogame/server/hub.py |Select-Object -Skip 26 -First 20
> git diff --check`
> - Wrote `./autogame/executor/windows_local.py` (+8 -3)
> - Wrote `./run_webgame.py` (+5 -1)
> - Ran `.\.venv\Scripts\python.exe -m pytest -q --no-cov tests/test_webgame_hotkeys.py tests/test_executor_hw.py tests/test_arbiter.py
> .\.venv\Scripts\python.exe run_webgame.py --help
> .\.venv\Scripts\python.exe -c "import mss;print('capture',mss.__version__)"`
>
> </details>
>
> System error
>
> You’ve hit your usage limit. Upgrade to Pro (https://chatgpt.com/explore/pro), visit https://chatgpt.com/settings/usage to purchase more credits or try again at 9:50 PM.
</details>
