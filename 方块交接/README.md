# 方块交接

[多帧框架和技能接口](multiframe_architecture/README.md) 支持参数化抓取、拉近、抬升、水平对齐、交接姿态调整、右爪贴面接手和放置朝向搜索。旧版 `structured_skills.py` 保留供早期抓取与抬升测试使用。

## 验证正式控制器的自动恢复

在仓库根目录运行以下命令。脚本使用种子 3 和固定动作请求，以原生 `task_success` 评分，无需模型密钥。

```bash
python 方块交接/skill_upgrade_20261213/run.py 0 hook0
python 方块交接/skill_upgrade_20261213/run.py 60 lift60
```

第一组在远处请求小端面抓取，检验规划失败后自动单指勾拉并重试。第二组检验抬升规划失败时的双指接触检查与闭爪拉近。结果保存在脚本目录下的 `hook0/seed_3/` 和 `lift60/seed_3/`，重复运行请换用新的输出目录名。恢复是否实际触发可在 `result.json` 的技能记录中核对。

## 复现早期固定流程的远距离 0° 场景

按[项目环境说明](../README.md)准备 RoboTwin、GPU、仿真资源及 FFmpeg。在仓库根目录运行以下命令，无需模型 API 密钥。

```bash
python 方块交接/hook_no_return_zero_20261212/run.py
```

固定种子为 3，方块横躺，中心坐标为 (−0.20, 0.20, 0.77) 米，高度随桌面偏置调整。左爪张开后用一根手指勾住远侧长边，向相机拉动并撤离。接着用 20° 俯角抓取小端面，拉近 15 cm，松爪撤离后直接常规抓取。两次撤离后均省去回初始位动作。后续执行抬升、水平对齐、姿态调整、交接和放置。

单指勾拉使用针对该场景的固定路径候选，作为实验前置动作执行。高层模型不会自动选择它。固定实验以原生 `task_success` 判定结果，未使用人工视觉判断。控制器把预设的小端面拉近序列计入一次恢复。日志中的 `stages_completed` 仅表示流程完成。

在脚本旁的 `seed_3/` 查看 `episode.mp4`、`result.json`、`hook.json`、`hook_contacts.json` 和 `grip_check.json`。再次运行前请将上次的输出目录移到其他位置。一次本地验证通过原生评分，耗时 9,400 个物理步，保留两次复位的对照为 10,627 步。该结果仅对应上述初始条件。

## 角度对照

以下脚本均接受 0、30、60 或 90 度，各自写入脚本旁的 `angle_NNN/seed_3/`。第二组保留原实验的小端面拉近后回位动作，不包含单指勾拉，可用于复现远距离 0° 的失败情形。

```bash
for angle in 0 30 60 90; do
  python 方块交接/angle_sweep_20261212/run.py "$angle"
  python 方块交接/far_small_end_sweep_20261212/run.py "$angle"
done
```

| 初始中心 XY（米） | 前置动作 | 单次测试通过原生评分的角度 |
| --- | --- | --- |
| (−0.20, 0.06) | 常规抓取 | 0°、30°、60°、90° |
| (−0.20, 0.20) | 小端面抓取并拉近 | 30°、60°、90° |

这些固定流程使用当前目录下的多帧控制器，保留接触与抓取诊断。若上游 RoboTwin 规划器未返回 `planner_status`，失败详情可能显示为 `unknown` 或空值。

## 接口测试

```bash
(cd 方块交接/multiframe_architecture && python -m unittest discover)
(cd 方块交接 && python -m unittest test_structured_skills)
```
