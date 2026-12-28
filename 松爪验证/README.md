# 全局松爪扰动与 GPU 验证

[扰动模块](../gripper_release.py)默认关闭。开启后，在指定技能内用一段物理步覆盖目标爪所有手指的驱动目标。每步执行原控制器指令后、物理求解前覆盖，求解后恢复当步原本的位置和速度目标。手臂轨迹、物体位姿和速度均由原任务及物理引擎控制。脉冲结束后若原命令仍是闭爪，空爪会重新闭合。技能结束或中断时立即结束覆盖，剩余步数不延续到下一个技能。

## 核验结果

两次有效注入均从技能内已经执行 150 步的时刻开始，连续覆盖 100 个物理步，目标归一化开度 1.0。由固定程序执行技能，未调用视觉模型，没有进行自动恢复。

|任务与场景|技能 / 机械爪|开始 / 注入 / 结束物理步|实测开度变化|首次记录两指均脱离|首次记录触桌|材料|
|---|---|---|---|---|---|---|
|原生方块，种子 0|handover_adjust / 左|1330 / 1480 / 1703|0.719 → 0.956|1520|1530|[配置](block.json) · [核验](block_seed0/seed_0/release_check.json) · [录像](block_seed0/seed_0/episode.mp4)|
|瓶身，种子 8|adjust_to_target / 右|1165 / 1315 / 1844|0.770 → 0.964|1415|1355|[配置](bottle.json) · [核验](bottle_seed8/release_check.json) · [录像](bottle_seed8/episode.mp4)|

开度由两指实际关节位置按仿真驱动量程归一化后取平均。量程下限为 −0.01 m，不能把数值直接解释为实际夹缝宽度的百分比。两次注入前均有双指接触且物体离桌。第一个采样点在注入前，之后第 1 步、每 10 步、脉冲结束及技能结束记录物理状态，因此首次记录的步号可能晚于实际接触变化。

方块落桌后仍然直立，姿态验证通过，控制器正常返回。该次只执行到姿态调整。瓶子先触桌，一指短暂保持接触，随后两指均脱离，瓶子在桌面滚动。两项任务的最终评分均为 false。注入核验检查时刻、覆盖时长、驱动目标、开度增量至少 0.1 和双指完全脱离，不能据此推断检测准确率或恢复成功率。

[方块首次尝试记录](block_seed3/seed_3/result.json)使用种子 3 和以往的远处横躺布置（x = −0.20 m，y = 0.06 m，偏航 60°）。抬升规划失败，未到达目标技能，状态为 skill_not_reached，注入次数为零。保留这次记录，并改用原生场景种子 0 验证同一份松爪配置。

## 启用和复现

从项目根目录启动。复核已有数据只需下列命令。

```bash
.runtime/robotwin/bin/python verify_gripper_release.py block --output 松爪验证/block_seed0 --check-only
.runtime/robotwin/bin/python verify_gripper_release.py bottle --output 松爪验证/bottle_seed8 --check-only
```

在 GPU 环境重跑两项固定动作验证时使用新的输出目录。激活脚本自动切换至 RoboTwin 目录。

```bash
source .runtime/activate.sh
python ../verify_gripper_release.py block --output ../runs/release_block
python ../verify_gripper_release.py bottle --output ../runs/release_bottle
```

方块的 run.py、interactive_run.py，瓶身的 run_model.py、run_interactive.py、run_fixed.py、run_multiframe_fixed.py，以及配对入口 run_b2_m.py 均接受 `--release-config 文件路径`。方块也可将 ReleaseConfig 传入 run_episode 的 release_config 参数。配对入口会复制配置到本次输出目录供两组共用，并在 comparison.json 记录各自的实际触发状态。示例使用已经配置好的模型接口。

```bash
python ../run_b2_m.py --task handover_block --normal --seeds 0 --release-config ../松爪验证/block.json --output ../runs/block_pair_release
python ../run_b2_m.py --task adjust_bottle --seeds 8 --release-config ../松爪验证/bottle.json --output ../runs/bottle_pair_release
```

## 参数

|字段|含义|
|---|---|
|skill|实际执行的技能名，例如 grasp、lift、receiver_closed、partial_release、handover_adjust、adjust_to_target、wait。复合技能按实际子动作指定。|
|arm|left 或 right，指实际被扰动的一侧。|
|trigger_step|从技能开始算起，已完成的物理步数。0 表示第一步求解前。整数区间如 [80,150] 表示从两端均包含的区间内随机选取一步。|
|trigger_ratio 和 reference_steps|替代 trigger_step，按预先标定的参考步数乘以比例向下取整。范围为 0 ≤ 比例 < 1。在线执行时无法提前知道技能真实总时长。|
|seed|仅用于松爪时机的独立随机种子，省略时使用 episode 种子。|
|mode|默认 free，按时执行，即使原本已张开也记录。held 要求触发时两指均接触目标物，条件不满足记为 not_held 并跳过。接触本身不能证明稳定抓持。|
|opening|驱动的绝对目标开度，默认 1.0。首轮实验采用全开。|
|duration_steps|覆盖步数，默认 100。若技能提前停止，记录实际步数和 truncated 标志。|
|occurrence 和 max_triggers|从第几次同名技能开始、最多选取几次连续出现的同名技能，均默认 1。held 只允许一次。错过的机会不顺延到重试。|

记录位于各次 result.json 的 gripper_release 字段。未到达技能为 skill_not_reached，目标技能没有执行到计划步为 step_not_reached，驱动覆盖生效为 injected。即使已注入也可能没有引起掉落。高层的 RGB、动作和执行反馈中不附加扰动配置、触发通知、接触或物体真值。批量实验应单独统计未触发、被截断及注入后任务未失败的样本。
