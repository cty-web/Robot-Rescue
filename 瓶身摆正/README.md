# 瓶身摆正：参数化技能库

模型入口默认让两组按任务规则选择初始臂并正上方抓取。每 100 步采集一次，每 400 步检查一次，B2 读取当前帧，M 读取最近四帧。两组都允许中断和恢复。技能结束后等待下一个检测点获取命令。人工拼图和旧版 --boundary-only 模式单独保留。详见 [B2 与 M 对照说明](../B2与M对照说明.md)。

这里是 RoboTwin `adjust_bottle` 的底层执行器，采用项目《提示词》中的高层技能序列 → 校验 → 底层目标生成与规划的架构。高层只使用 RGB、阶段和合法历史；技能内部调用平台现有动作，它们可使用物体位姿等仿真信息。交互器负责动作预算、采样和滚动等待，模型运行器负责传递视觉指令。

原任务依次抓取、沿工具轴退开、将瓶子移动到对应机械臂的预设目标位姿（夹爪保持闭合）。`adjust_to_target` 复用原任务的 `place_actor` 调用：名称中的 place 是平台接口名，并不意味着把瓶子放到桌面或松开。原任务的最终评分主要检查位置和高度，不能单凭该评分证明瓶子姿态达到额外要求。

## 技能接口

每次调用使用一个字典；整个序列最多 8 项，调用前先校验全部内容。涉及对象的技能必须指定 `"target": "current_target"`，它固定指本任务瓶子；距离单位为米，数字必须有限且不接受布尔值。数值范围为开发接口限制，并不意味着所有候选均已验证可行。

| 技能 | 参数（默认值；允许范围） | 功能 |
| --- | --- | --- |
| `grasp` | `pre_grasp_distance_m`（0.1；0.02–0.15），`grasp_distance_m`（0；0–0.05） | 可另传 `approach_angle_deg`（0–90°）指定接近角，省略时保留原生抓取 |
| `lift` | `distance_m`（0.1；0.02–0.2） | `axis="arm"`（默认）沿工具轴撤离，`axis="world"` 沿世界 +Z 抬升 |
| `single_finger_hook` | `distance_m`（0.14；0.02–0.20），`approach_angle_deg`（首选35°；20–55°） | 张开夹爪，用一指从横躺瓶身远侧向相机一侧钩拉，退出后观察滚动。仅适用近 X 轴且有桌面支撑的瓶子。 |
| `pull_toward_camera` | `distance_m`（0.14；0.01–0.20） | 保持闭爪，按瓶身功能点指向头部相机的水平投影拉近 |
| `retreat_gripper` | `distance_m`（0.10；0.02–0.20） | 瓶子有桌面支撑时松爪，沿工具接近方向的反方向退出 |
| `retract_held` | `distance_m`（0.14；0.01–0.20） | 指定 `target=current_target`，检查所选臂闭爪指令状态，沿世界 −Y 回撤，目标高度和朝向不变。调用前应确认已持瓶离桌，闭爪状态不能证明抓稳。固定程序 `run_multiframe_fixed.py --retract-m 0.14` 可在抬升后插入此动作，缺省不插入。 |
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

在此目录运行 `python3 -m unittest -v test_skills.py` 可用模拟对象检查参数校验、调用映射和失败中断；此测试不启动 RoboTwin，也不能证明真实轨迹可达、碰撞安全或物理成功。下一步应以固定种子在仿真中分别验证默认正常流程和当前状态下的失败恢复，再接入视觉控制器。

## 正上方抓取与桌面恢复

适用于 ALOHA 机械臂、桌面横躺瓶子和在线规划。以下为独立动作，交互器每次只执行第一项，按最新反馈重新选择。原生固定程序仍使用原抓取策略。

```json
[
  {"skill":"grasp","target":"current_target","approach_angle_deg":90},
  {"skill":"lift","target":"current_target","axis":"world","distance_m":0.10},
  {"skill":"pull_toward_camera","target":"current_target","distance_m":0.14},
  {"skill":"retreat_gripper","target":"current_target","distance_m":0.10}
]
```

上面的四项是参数示例，不能作为连续动作直接执行。

1. 正抓后竖直抬升若返回 `lift / planning_failed`，确认瓶子还在桌面且仍夹持，直接拉近，复查后再竖直抬升。无需松爪。
2. 正抓若返回 `pregrasp / planning_failed` 或 `approach / planning_failed`，可显式指定较小角度抓取。斜抓后直接拉近，再调用 `retreat_gripper`。交互器会设置 `rolling_wait_required`，直接发送 wait，不再发送 start_rolling_recovery。连续三个窗口确认静止后再从90°抓取。单独调用底层执行器时由调用方管理等待。
3. 正抓并竖直抬升后，确认瓶子随动且离桌，再执行 `adjust_to_target`。上述分支由高层选取，底层不会擅自重试、切换角度或重置场景。

角度从水平面起算，90°为竖直向下，和瓶子在桌面的朝向角无关。指定角度时须先张爪，预抓取距离须大于最终接近距离。底层只尝试同角度的两种夹爪朝向及沿瓶身长轴的接近方向，完整规划预抓取和接近后执行。闭爪前检查工具轴方向误差不超过2°。0°等极端角度可能受瓶身几何阻挡。桌面拉近使用间隔不超过3厘米的等高目标点，实际轨迹仍需仿真验证。

新增动作通过 `RecoveryFailure.stage/reason` 和交互器的 `failure_stage/failure_reason` 报告失败。只有抓取或抬升的 `planning_failed` 表示该动作规划未通过、尚未运动。退爪的 `retreat / planning_failed` 发生在松爪之后。`grip_unconfirmed`、`pull_contact_lost`、`lift_unconfirmed`、`angle_mismatch` 和执行错误均需重新观察。接触检查使用底层双指及桌面接触信息，不能证明持续夹稳。高层不接收原始接触数据或位姿。

在本目录用 `../.runtime/robotwin/bin/python -m unittest discover -v` 执行模拟对象测试。几何测试依赖 NumPy 和 transforms3d，不加载仿真环境。

## 最后一个任务动作的视觉判断

交互运行器 `run_interactive.py` 中，`adjust_to_target` 是瓶身摆正的最后一个任务动作。其正常返回后，高层必须先看动作前、过程和带完成标记的结束 RGB 帧，再在下一条 JSON 中显式提交观察结果：

```json
{"done": true, "final_visual_observation": {"obvious_failure": false, "evidence": "瓶子随夹爪移动，离开画面前未见掉落"}}
```

按当前约定：没有看到明显失败特征时记录 `success`；看见瓶子掉落、留在原处等明显失败特征时将 `obvious_failure` 设为 `true`，记录 `failed`。如果遮挡或画面外导致没有看到失败特征，同样按本规则记录成功；这只是高层的视觉判断，不证明实际物理状态或原任务独立评分成功。动作规划/执行失败始终记录失败。不能通过省略观察结果、传入非布尔值或空依据绕过判断；该规则只适用于最后任务动作，不适用于抓取、抬升或后续等待。

这套交互器本身不识别图像，`obvious_failure` 和视觉依据由 Codex 或操作者看图后填写；不得把动作接口正常返回直接当成已完成视觉观察。独立评分仍只保存在评测记录中，不提供给高层。判断日志存于 `result.json` 的该动作 `final_visual_judgment` 字段。使用 `python3 -m unittest -v test_final_action.py` 检验规则与接口。

## 掉落后等待滚动停止再恢复

高层根据 RGB 发现瓶子掉落且可能滚动时，在下一条 `wait` 指令中写入 `"start_rolling_recovery": true` 和可见证据。此后交互器只接受等待或终止，直到高层检查了三个**不同等待窗口**的多帧，并连续报告 `stationary`。每个窗口至少 100 个物理步且至少三帧；例如每次 `{"skill":"wait","steps":125}`。每次等待后，高层须在下一条指令中给出 `"rolling_observation":{"motion":"stationary","evidence":"多帧中瓶子位置及朝向无明显变化"}`；运动或看不清时分别填 `moving` 或 `uncertain`，会清零连续静止计数。最多观察 12 个窗口，仍未达到条件时只允许结束，不能盲目抓取。遮挡、出视野或帧不足不得认定为静止。阈值是开发测试配置，须在独立样例上验证。

闸门仅依据高层的视觉报告和等待帧的时间信息，不读取瓶子的仿真位姿或速度。满足停止条件后，高层可依次选择张爪、返回、重新抓取和抬升，再检查瓶子是否随动；整个过程不重置场景。松爪退爪技能会自动触发等待，其他掉落仍需高层显式启动。运行 `python3 -m unittest -v test_rolling_recovery.py` 检验等待门槛和超时。

开发时可在运行器启用 `--roll-after-drop`，并在抬升完成后发送带 `"test_disturbance":"open_after_lift"` 的张爪动作。张爪动作返回后，测试端一次性给瓶子施加线速度与角速度增量，其后由物理仿真继续演化；不重置场景，也不将物体位姿或速度提供给视觉高层。`--roll-speed` 和 `--roll-spin` 分别控制世界 -Y 方向速度增量（米/秒）与世界 X 轴角速度增量（弧度/秒），扰动参数写入开发日志。这是人为构造的扰动，并非证明自然掉落一定发生同样滚动。


## 单指钩拉

调用示例 `{"skill":"single_finger_hook","target":"current_target","distance_m":0.14,"approach_angle_deg":35}`。调用前完全张爪。适用于与 X 轴夹角不超过30°的近水平瓶身。沿垂直于瓶身长轴、指向头部相机一侧的桌面方向回拉。钩拉角度为优先候选，只有在执行前才能换候选。运动开始后不重复钩拉。接触和回拉轨迹按原规划速度的约三分之一执行。退出时净拉近不足指令一半则报告 `draw / insufficient_pull`。发生活动后，交互器启动滚动等待，必须等待连续三个窗口确认静止后才能重新操作。不得把动作返回当作停稳或正抓可达的证明。

远距离 0° 首次试验见 [记录](历史实验/单指钩拉_20261214/实验记录.md)。

## 单指端部钩拉

`{"skill":"pivot_bottle","target":"current_target","end":"bottom","offset_fraction":0.8,"distance_m":0.08,"approach_angle_deg":35}`。瓶身横躺且接近 X 轴时，在张爪状态下选择瓶底 bottom 或瓶口 cap 一侧，沿长轴偏移模型半长的 0.5–0.88 倍，向相机侧回拉 0.02–0.16 米，接近角 20°–55°。默认值如示例。执行前可搜索不同侧倾和夹爪翻转方向，执行后不自动重复。动作返回只说明轨迹完成，需独立检查实际水平转角。首次仅测瓶底端，见[结果](历史实验/端部钩拉_20261215/结果.md)。

## 单臂圆弧钩拉

`{"skill":"rotate_hook","target":"current_target","end":"bottom","pivot":"cap","offset_fraction":0.8,"rotation_deg":45,"approach_angle_deg":35,"angular_speed_deg_s":15}`

适用于张爪、瓶身近似沿 X 轴横躺并接触桌面的状态。end 可选 bottom 或 cap，虚拟支点 pivot 必须是另一端。支点固定在该端初始坐标，不施加物理固定。将工作端向相机方向转动 5°–90°，每段目标不超过 5°，腕部与工具朝向同步绕世界 Z 轴旋转。速度参数为名义值（5–30°/秒），规划较慢时不加速。接近角为优先候选，运动前可以换角度规划，运动后不重试。返回成功仅说明动作完成，需另行判断瓶身角度及是否静止。见[首次试验](历史实验/圆弧钩拉_20261215/结果.md)。

- [历史实验目录](历史实验/README.md)
