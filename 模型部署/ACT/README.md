# RoboTwin ACT 动作策略（本地部署）

这两份 ACT 权重是基于视觉和机器人关节状态生成关节动作的**底层单任务策略**，不是视觉语言模型：它们不接收自然语言任务指令，也不输出任务阶段、滚动状态或恢复技能序列。原来的高层视觉监测及共享技能架构没有被替换。ACT 可以作为独立策略测试，不能仅凭接口接通就宣称它支持任意阶段技能或从扰动状态恢复。

## 模型来源

| 任务 | 来源 | 本地目录 | 训练检查点 | 图像顺序 |
| --- | --- | --- | --- | --- |
| 瓶身摆正 `adjust_bottle` | [Avada11/RoboTwin-Model-AgileX-ACT](https://huggingface.co/Avada11/RoboTwin-Model-AgileX-ACT/tree/main) | `adjust_bottle/demo_clean-100/100/` | `policy_epoch_6000_seed_100.ckpt` | 头、左腕、右腕 |
| 方块交接 `handover_block` | [Avakn/robotwin2-checkpoints](https://huggingface.co/Avakn/robotwin2-checkpoints) | `handover_block/demo_clean-50/seed_1/` | `policy_last.ckpt` | 头、右腕、左腕 |

用户给出的 Avada11 仓库公开文件列表有瓶身摆正，没有 `handover_block` 权重；方块权重来自独立研究者 Avakn，不是来自该仓库。方块模型卡称使用 50 条 `demo_clean` 示例、aloha-agilex、14 维动作。文件夹名 `demo_clean-100` 暗示瓶身模型的训练配置，但原仓库缺少充分的模型说明，不能仅凭目录名断言完整训练细节。

两个检查点各约 336 MB。`act_bottle.py` 使用本项目 `RoboTwin/XPolicyLab/policy/ACT` 里的 ACT 网络，严格匹配权重张量，使用各自的统计文件做归一化。权重以 PyTorch `weights_only=True` 加载；统计文件通过受限的 pickle 类白名单读取。不会运行检查点中的任意 Python 对象。两模型的相机顺序不同，适配器分别固定；每次输入为三张 RGB 图和 14 维关节/夹爪状态，输出为 14 维目标关节/夹爪动作。序列分块长度 50，默认按每一步重新预测并进行时间聚合。

仓库及权重的不可变版本和 SHA-256：

- 瓶身仓库提交 `c248f2181c997ffa987d3a932b57f3c25c0482ed`；权重 `177525253db1e1b23fe3e6baf890584bc14ca12846f07a20cf6bed02d0831233`；统计 `5a1ceb94f4aa35b9b679430d74f31be3440f4b5011f73a1ce5ffbfd54bfae0a8`。
- 方块仓库提交 `338ca90836e8ae58a441b6f0b368c3d64d25866a`；权重 `292365c910b32dd5e42b3a348192a52c82d2fb35b09a56f7994b5c1dacc4aab0`；统计 `d6654f68254bfcfdd9dd8c5c4e74643d134159dfec24f0ed20e8c31515d79a85`。

## 运行单次任务

使用项目已有环境和 GPU，从项目根目录运行；输出路径须不存在，避免覆盖：

```bash
source .runtime/activate.sh
python ../模型部署/ACT/run_episode.py --task adjust_bottle --seed 8 --output ../模型部署/ACT/瓶子新运行
python ../模型部署/ACT/run_episode.py --task handover_block --seed 8 --output ../模型部署/ACT/方块新运行
```

默认动作上限由任务配置给出（瓶子 400、方块 800），可用 `--max-actions` 限制。每个结果目录保存 `result.json` 和 `episode.mp4`；视频每策略动作记录一帧，以 10 FPS 播放，不代表真实执行时间。脚本需要本机 CUDA GPU 及项目现有 RoboTwin、SAPIEN、cuRobo 环境。

## 已验证与限制

- 两个权重和统计文件均与发布仓库的 SHA-256 一致，GPU 均能加载并输出有限的 14 维动作。
- 瓶身模型已用真实仿真观测完成一次单步接口测试；单次种子 8 回合在 103 个策略动作后达到任务内置评分成功，见 `完整回合_seed8/`。这不是可靠成功率，也不能仅凭瓶子任务评分证明姿态符合额外要求。
- 方块模型在单次种子 8 回合中，263 个策略动作后达到任务内置评分成功，见 `方块交接回合_seed8/`。一次运行无法说明稳定性或受扰恢复能力；两次仿真都没有人为注入扰动。
- 这些策略输出整个任务的连续底层动作，不具备高层失败诊断和结构化技能选择能力；用它们收集自然失败案例时，应与当前 B1/B2/M 共用执行器的正式比较方案分开。
