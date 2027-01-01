# 机器人救场：仿真监测与恢复

本仓库包含 RoboTwin 方块交接和瓶身摆正任务的固定流程、视觉监测、恢复技能与扰动实验代码。主要开发版本位于 `stage_validation/multiframe_architecture/`、`瓶身摆正/` 和仓库根目录；`方块交接/multiframe_architecture/` 保留与当前方块技能对应的旧路径兼容副本。`slip-hold-lab/` 和各历史归档为独立的历史研究代码，不能与当前正式流程直接混用。

## 当前入口

- `run_b1_block.py`：方块 B1 固定阶段基线，采用原生竖直初始场景。
- `run_b1_bottle.py`：瓶身 B1 固定阶段基线，默认种子为 1–4、6–11；阶段预算是暂定值。
- `run_b2_m.py`：B2 单帧和 M 四帧的配对运行入口；方块使用 `--normal` 选择原生竖直初始场景。
- `stage_validation/multiframe_architecture/`、`瓶身摆正/`：当前控制器、技能、模型入口与测试。
- `gripper_release.py`、`block_disturbance.py`、`generate_block_disturbances.py`：松爪及方块扰动计划实现；瓶身遮挡和抓取目标偏差目前仅有固定流程注入验证，尚未接入瓶身正式 B2/M 入口。
- `技能快照/B2_M_20261229_metrics_v6_base/`：当前 B2/M 冻结快照；配对入口校验与工作文件的哈希。
- [扰动识别指标使用说明](高层扰动识别指标使用说明.md)：检出率和类型识别准确率的记录与评分。
- [B2/M 协议](B2与M对照说明.md)、[方块扰动方案](方块交接随机扰动方案.md)、[瓶身说明](瓶身摆正/README.md)、[旧版仓库说明](项目文档/仓库旧版说明.md)。

## 环境与运行

需要独立安装 RoboTwin、所需资产、NVIDIA GPU 与兼容的 CUDA/Python 环境。在仓库根目录准备 `RoboTwin/`，根据项目环境启用 Python；RoboTwin、虚拟环境、模型权重、实验图像和录像不随此仓库分发。已有部署说明的部分本机路径仅作历史参考。

```bash
python run_b1_block.py
python run_b1_bottle.py
python run_b2_m.py --task handover_block --normal --seeds 1 2 --output runs/block_pair
python run_b2_m.py --task adjust_bottle --seeds 1 2 --output runs/bottle_pair
```

B2/M 需要配置可处理图像的模型服务；服务地址和模型名通过命令参数提供，API 密钥通过环境变量传递。不要把密钥写入仓库。上面的输出路径必须尚不存在。具体检测规则、共享预算与功能限制以协议文档及代码为准。

技能正常返回不代表物理成功；任务原生评分与视觉判断应分开记录。实验输出及录像为本机数据，仓库不包含所有历史运行记录。

## 方块交接实验归档

[下载源码、结构化数据和实验日志（ZIP）](archives/Robot-Rescue-s10-38c97f6.zip) · [SHA-256 校验值](archives/Robot-Rescue-s10-38c97f6.zip.sha256)

归档基于提交 `38c97f6`。解压后先读 `ARCHIVE.md`，正式结果位于 `runs/s10/`。种子 7、8、9 使用复测记录，汇总跨越三个代码版本。包内同时保留诊断和历史记录，统计时请勿重复计入。归档不含图片、录像、权重、缓存或 API 密钥。
