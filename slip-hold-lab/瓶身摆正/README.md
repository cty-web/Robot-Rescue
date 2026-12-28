# 瓶身摆正：参数化技能库

这里是 RoboTwin `adjust_bottle` 的底层执行器，采用项目《提示词》中的高层技能序列 → 校验 → 底层目标生成与规划的架构。高层只使用 RGB、阶段和合法历史；技能内部调用平台现有动作，它们可使用物体位姿等仿真信息。此目录还提供按技能边界采集多帧的交互运行器和固定流程观察脚本；不提供自动图像识别模型或固定周期实验基线。

原任务依次抓取、沿工具轴退开、将瓶子移动到对应机械臂的预设目标位姿（夹爪保持闭合）。`adjust_to_target` 复用原任务的 `place_actor` 调用：名称中的 place 是平台接口名，并不意味着把瓶子放到桌面或松开。原任务的最终评分主要检查位置和高度，不能单凭该评分证明瓶子姿态达到额外要求。

## 技能接口

每次调用使用一个字典；整个序列最多 8 项，调用前先校验全部内容。涉及对象的技能必须指定 `"target": "current_target"`，它固定指本任务瓶子；距离单位为米，数字必须有限且不接受布尔值。数值范围为开发接口限制，并不意味着所有候选均已验证可行。

| 技能 | 参数（默认值；允许范围） | 功能 |
| --- | --- | --- |
| `grasp` | `pre_grasp_distance_m`（0.1；0.02–0.15），`grasp_distance_m`（0；0–0.05） | 通过原生 `grasp_actor` 从当前状态生成并执行瓶子的准备、接近、闭爪动作 |
| `lift` | `distance_m`（0.1；0.02–0.2） | 按原任务使用 `move_axis="arm"`，沿工具轴撤离，不承诺沿世界竖直方向 |
| `adjust_to_target` | `pre_distance_m`（0；0–0.15），`distance_m`（0.02；0–0.05） | 依据当前物体和工具状态，调用原任务目标及功能点 0，运动期间夹爪保持闭合 |
| `move_by` | `x_m`、`y_m`、`z_m`（均默认为 0；各 −0.2–0.2） | 世界坐标系中的相对位移 |
| `open_gripper`、`close_gripper` | `position`（分别默认为 1、0；0–1） | 调用夹爪接口 |
| `return_to_start` | 无 | 当前机械臂返回原始姿态 |
| `wait` | `steps`（125；整数 1–1000） | 推进物理步 |

调用示例（`task` 为已初始化的 `adjust_bottle`，`arm` 为调用方确定的 `ArmTag`）：

```python
from skills import SkillExecutor

executor = SkillExecutor(task, arm)
actions = [
    {"skill": "grasp", "target": "current_target"},
    {"skill": "lift", "target": "current_target", "distance_m": 0.1},
    {"skill": "adjust_to_target", "target": "current_target"},
]
executor.execute_sequence(actions)
```

`execute_sequence` 先校验完整序列，技能抛出异常即中断后续动作。`after_skill` 回调可在技能边界返回 `False` 取消剩余动作；如果要在每次观测后重新规划，推荐先对完整序列调用 `validate_actions`，再逐项 `execute` 并按需要丢弃旧序列。当前技能不能在执行过程中中断并检查，固定周期的采样、暂停和更新需由外部控制器实现；不能把该接口本身称为已完成的固定周期监测。

规划失败标志已为假时拒绝调用，不清除此标志，不重置、回滚或直接设置物体位姿。出现动作执行异常时返回不含位姿的通用 `SkillExecutionError`；外部不应把底层原始异常、堆栈、内部日志或评测真值传给高层。技能正常返回只表示动作接口返回，并不证明抓稳或任务成功。必须由独立视觉监测及独立评测判断。物理步数、模型调用、恢复次数预算应由外部控制器强制执行，并为其设计明确的停止原因。可在构造执行器时通过 `interrupt_exceptions=(BudgetExceeded,)` 显式指定控制器的预算等中断异常，使其原样向调用者传播；调用者须过滤其中的信息后再反馈高层。

在此目录运行 `python3 -m unittest -v test_skills.py` 可用模拟对象检查参数校验、调用映射和失败中断；此测试不启动 RoboTwin，也不能证明真实轨迹可达、碰撞安全或物理成功。已有开发测试使用操作者查看 RGB 多帧并提交决策；尚未接入自动视觉控制器。

## 可配置模型驱动

`run_model.py` 将交互器输出的多帧拼图交给可配置的视觉模型，并将模型 JSON 指令传回交互器；接口配置及限制见 [多模型高层接入说明](../多模型高层接入.md)。这需要支持图像输入的模型，尚未对任意模型完成端到端仿真验证。

## 多帧交互运行

从本仓库根目录启动（需按根 README 准备 RoboTwin 环境，输出目录必须不存在）：

```bash
python 瓶身摆正/run_interactive.py --seed 8 --output /tmp/bottle-interactive-seed8
```

运行器输出初始多帧文件路径，随后输出 `WAIT_FOR_JSON` 并暂停，等待高层或操作者在标准输入逐行提交 JSON。每次只执行动作序列的第一项，保存动作前、过程及带结束标记的 RGB 帧和拼图，然后等待下一次决策。示例（机械臂由观察者根据画面选择）：

```json
{"arm":"right","actions":[{"skill":"grasp","target":"current_target"}]}
{"arm":"right","actions":[{"skill":"lift","target":"current_target","distance_m":0.1}]}
```

抓取后不直接判定抓稳；观察抬升前后的多帧，判断瓶子是否随夹爪移动及有无掉落。图像判断由高层或操作者完成，运行器不会自动识别随动或失败。评分由独立任务评测器记录，不提供给高层；底层技能使用仿真状态规划目标。运行器按技能边界提供观察，并非执行中固定周期暂停判断。固定动作顺序的多帧记录可用 `run_multiframe_fixed.py --seed 1 --output /tmp/bottle-fixed-multiframe`，其判断不会改变固定程序。

## 最后一个任务动作的视觉判断

交互运行器 `run_interactive.py` 中，`adjust_to_target` 是瓶身摆正的最后一个任务动作。其正常返回后，高层必须先看动作前、过程和带完成标记的结束 RGB 帧，再在下一条 JSON 中显式提交观察结果：

```json
{"done": true, "final_visual_observation": {"obvious_failure": false, "evidence": "瓶子随夹爪移动，离开画面前未见掉落"}}
```

按当前约定：没有看到明显失败特征时记录 `success`；看见瓶子掉落、留在原处等明显失败特征时将 `obvious_failure` 设为 `true`，记录 `failed`。如果遮挡或画面外导致没有看到失败特征，同样按本规则记录成功；这只是高层的视觉判断，不证明实际物理状态或原任务独立评分成功。动作规划/执行失败始终记录失败。不能通过省略观察结果、传入非布尔值或空依据绕过判断；该规则只适用于最后任务动作，不适用于抓取、抬升或后续等待。

这套交互器本身不识别图像，`obvious_failure` 和视觉依据由 Codex 或操作者看图后填写；不得把动作接口正常返回直接当成已完成视觉观察。独立评分仍只保存在评测记录中，不提供给高层。判断日志存于 `result.json` 的该动作 `final_visual_judgment` 字段。使用 `python3 -m unittest -v test_final_action.py` 检验规则与接口。

## 掉落后等待滚动停止再恢复

高层根据 RGB 发现瓶子掉落且可能滚动时，在下一条 `wait` 指令中写入 `"start_rolling_recovery": true` 和可见证据。此后交互器只接受等待或终止，直到高层检查了三个**不同等待窗口**的多帧，并连续报告 `stationary`。每个窗口至少 100 个物理步且至少三帧；例如每次 `{"skill":"wait","steps":125}`。每次等待后，高层须在下一条指令中给出 `"rolling_observation":{"motion":"stationary","evidence":"多帧中瓶子位置及朝向无明显变化"}`；运动或看不清时分别填 `moving` 或 `uncertain`，会清零连续静止计数。最多观察 12 个窗口，仍未达到条件时只允许结束，不能盲目抓取。遮挡、出视野或帧不足不得认定为静止。阈值是开发测试配置，须在独立样例上验证。

闸门仅依据高层的视觉报告和等待帧的时间信息，不读取瓶子的仿真位姿或速度。满足停止条件后，高层可依次选择张爪、返回、重新抓取和抬升，再检查瓶子是否随动；整个过程不重置场景。只有高层显式启动该流程后才会生效，不会自动检测掉落。运行 `python3 -m unittest -v test_rolling_recovery.py` 检验等待门槛和超时。

开发时可在运行器启用 `--roll-after-drop`，并在抬升完成后发送带 `"test_disturbance":"open_after_lift"` 的张爪动作。张爪动作返回后，测试端一次性给瓶子施加线速度与角速度增量，其后由物理仿真继续演化；不重置场景，也不将物体位姿或速度提供给视觉高层。`--roll-speed` 和 `--roll-spin` 分别控制世界 -Y 方向速度增量（米/秒）与世界 X 轴角速度增量（弧度/秒），扰动参数写入开发日志。这是人为构造的扰动，并非证明自然掉落一定发生同样滚动。
