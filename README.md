# Robot Rescue（机器人救场）

RoboTwin 仿真中的方块交接、瓶身摆正、基础动作和多帧恢复架构。这里保留可复核的验证范围，不表示机器人可在任意场景中可靠恢复。

## 内容

- `方块交接/multiframe_architecture/`：多帧视觉监测与参数化恢复技能，包含小端面抓取及拉近、方块长轴水平对齐、放置朝向参数，以及 DeepSeek 高层提示词。场景 A 可向高层提供真值夹角，详见该目录说明。
- `方块交接/structured_skills.py`：结构化抓取与抬升执行器；使用当前物体状态重新规划。正常和人为扰动后的种子 0 各验证一次，抬升分别约 9.93 cm 和 9.79 cm。该实验没有完成双臂交接或最终放置，也没有自动视觉判断。
- `瓶身摆正/run_interactive.py`：按技能边界保存 RGB 多帧，由高层或操作者判断瓶子是否随动并提交下一动作；不包含自动图像识别模型，详见 [瓶身摆正说明](瓶身摆正/README.md)。
- `瓶身摆正/skills.py`：瓶子抓取、工具轴撤离、目标调整、张爪、返回和等待。固定流程种子 1–4 的原任务评分成功；另一次种子 8 人为松爪后等待、重新抓取和调整的开发测试评分成功。视觉决策当时由操作者根据 RGB 帧提供，单次测试不能证明普遍恢复能力。末帧部分出视野，原任务评分主要检查位置和高度，不能单凭评分证明最终姿态。
- `模型部署/ACT/`：两个已经在仿真运行的单任务 ACT 模型适配器和运行脚本。它们是底层完整任务策略，不是视觉语言模型或失败恢复控制器。
- `results/`：ACT 种子 1–50 的逐次结果摘要；不包含录像、权重或本机绝对路径。

参数范围是接口校验范围，不代表每个参数组合均完成物理验证；动作正常返回也不等于任务成功。多帧架构的高层规则由模型根据提示词给出建议，不保证每次都按预期执行；小端面抓取、水平对齐和交接曾进行单次场景实验，带角度的 cuRobo 放置及完整自动恢复尚未完成端到端验证。

## 可配置的视觉高层模型

方块交接和瓶身摆正支持配置 OpenAI Chat Completions 兼容的多模态接口；其他 API 协议可以通过可信本地适配器接入。瓶身模型入口会调用现有交互器，保留动作校验及滚动恢复规则。支持程度取决于具体模型的图像输入和 JSON 输出能力；详见 [多模型高层接入说明](多模型高层接入.md)。

## ACT 测试结果

使用 `demo_clean`，未人为注入扰动，成功按 RoboTwin 的任务评分记录：

| 任务 | 测试种子 | 成功 | 其他结果 |
| --- | --- | ---: | --- |
| 方块交接 | 1–50 | 26 | 24 次到达 800 动作上限 |
| 瓶身摆正 | 1–50 | 38 | 12 次初始化不稳定，未执行策略 |

瓶身结果是 38/38 个成功初始化回合达到任务评分，不应写成 50/50。两个结果均不能证明扰动恢复能力或真实机器人可靠性。

## 环境与运行

需 NVIDIA GPU、Python 3.10、PyTorch 2.4.1 + CUDA 12.1，以及按 [RoboTwin 官方说明](https://github.com/RoboTwin-Platform/RoboTwin) 安装的 SAPIEN、cuRobo 和机器人/物体资源。测试时使用 RoboTwin 提交 `ea8b21121ebb3cd201ff5b3fe361944ac94eda3f`、XPolicyLab 提交 `fa431ecd893ee706883e64fe5fe1464ec8cd928d`、cuRobo v0.7.8（`d64c4b005459db10c5dd867d8b30a87d5bda9bdb`）。环境安装与资源下载请参考上游文档；本仓库不附带第三方仿真器或资源。

在本仓库根目录放置上述版本的 `RoboTwin/`，并在其中放置对应 `XPolicyLab/`。安装好环境和资源后，单次运行（输出目录必须不存在）：

```bash
python 模型部署/ACT/run_episode.py --task handover_block --seed 8 --output /tmp/handover-seed8
python 模型部署/ACT/run_episode.py --task adjust_bottle --seed 8 --output /tmp/bottle-seed8
python 瓶身摆正/run_fixed.py --seed 1 --output /tmp/bottle-fixed-seed1
```

ACT 需要分别下载以下两个仓库固定版本的权重和统计文件，放入给定路径。两份权重各约 336 MB，不随代码分发；请遵守来源仓库的条款。

| 任务 | 来源与固定版本 | 本仓库路径 | SHA-256（权重；统计） |
| --- | --- | --- | --- |
| 瓶身 | [Avada11/RoboTwin-Model-AgileX-ACT](https://huggingface.co/Avada11/RoboTwin-Model-AgileX-ACT/tree/c248f2181c997ffa987d3a932b57f3c25c0482ed)，`c248f2181c997ffa987d3a932b57f3c25c0482ed` | `模型部署/ACT/adjust_bottle/demo_clean-100/100/`：`policy_epoch_6000_seed_100.ckpt`、`dataset_stats.pkl` | `177525253db1e1b23fe3e6baf890584bc14ca12846f07a20cf6bed02d0831233`；`5a1ceb94f4aa35b9b679430d74f31be3440f4b5011f73a1ce5ffbfd54bfae0a8` |
| 方块 | [Avakn/robotwin2-checkpoints](https://huggingface.co/Avakn/robotwin2-checkpoints/tree/338ca90836e8ae58a441b6f0b368c3d64d25866a)，`338ca90836e8ae58a441b6f0b368c3d64d25866a` | `模型部署/ACT/handover_block/demo_clean-50/seed_1/`：`policy_last.ckpt`、`dataset_stats.pkl` | `292365c910b32dd5e42b3a348192a52c82d2fb35b09a56f7994b5c1dacc4aab0`；`d6654f68254bfcfdd9dd8c5c4e74643d134159dfec24f0ed20e8c31515d79a85` |

两模型相机顺序不同，适配器分别指定。模型权重使用 PyTorch `weights_only=True` 加载，统计文件使用受限的反序列化类白名单。输出的 `result.json` 和视频仅用于仿真复核。ACT 的单次推理上限依任务配置（瓶子 400，方块 800）；视频 10 FPS 不代表实际运行速度。

技能接口可在已初始化的 RoboTwin 任务中调用；方块 `Executor.execute` 接受预先校验的动作列表，瓶子 `SkillExecutor.execute_sequence` 接受动作列表和可选的技能后回调。执行器可使用仿真真值生成底层目标，默认不把该信息当成视觉高层输入；多帧架构显式启用 `--scene-a` 时，高层额外接收方块长轴真值及其与 X 轴的夹角。

不启动仿真的接口测试：

```bash
(cd 方块交接 && python3 -m unittest -v test_structured_skills.py)
(cd 瓶身摆正 && python3 -m unittest -v test_skills.py)
```
