# 失败案例视频和日志

视频为按原种子与配置重新运行生成，不是历史运行的原始录像。
每个目录内 replay_result.json 为这次重放结果，original_logs 为之前保存的原始日志。
画面左侧为头部相机，右侧为观察相机；以 10 帧/秒采样展示，不含规划等待的真实墙钟时间。

GRASP FAULT OPEN 表示测试人为将首次夹爪闭合改成保持张开；NORMAL 和 FIXED 未注入该扰动。
INIT 是环境稳定性检查，不是机器人操作或抓取失败。V1/V2 使用不同固定预算。

| 重放目录 | 任务 | 种子 | 条件 | 重放结果 | 时长 |
| --- | --- | ---: | --- | --- | ---: |
| [block_fixed_v1_seed20](block_fixed_v1_seed20/replay.mp4) | handover_block | 20 | 不扰动，固定预算 | 失败 | 22.1 秒 |
| [block_fixed_v2_seed20](block_fixed_v2_seed20/replay.mp4) | handover_block | 20 | 不扰动，固定预算 | 失败 | 27.3 秒 |
| [block_fixed_v2_seed30](block_fixed_v2_seed30/replay.mp4) | handover_block | 30 | 不扰动，固定预算 | 失败 | 27.3 秒 |
| [block_miss_seed0](block_miss_seed0/replay.mp4) | handover_block | 0 | 人为抓空，无恢复 | 失败 | 9.8 秒 |
| [block_miss_seed2](block_miss_seed2/replay.mp4) | handover_block | 2 | 人为抓空，无恢复 | 失败 | 9.8 秒 |
| [block_normal_seed20](block_normal_seed20/replay.mp4) | handover_block | 20 | 不扰动，专家动作 | 失败 | 10.6 秒 |
| [block_normal_seed30](block_normal_seed30/replay.mp4) | handover_block | 30 | 不扰动，专家动作 | 失败 | 5.8 秒 |
| [bottle_init_seed5](bottle_init_seed5/replay.mp4) | adjust_bottle | 5 | 初始化稳定性检查 | 初始化中止/无评分 | 11.2 秒 |
| [bottle_miss_seed0](bottle_miss_seed0/replay.mp4) | adjust_bottle | 0 | 人为抓空，无恢复 | 失败 | 8.9 秒 |
| [bottle_miss_seed1](bottle_miss_seed1/replay.mp4) | adjust_bottle | 1 | 人为抓空，无恢复 | 失败 | 9.0 秒 |
| [bottle_miss_seed2](bottle_miss_seed2/replay.mp4) | adjust_bottle | 2 | 人为抓空，无恢复 | 失败 | 9.4 秒 |
| [bottle_miss_seed7](bottle_miss_seed7/replay.mp4) | adjust_bottle | 7 | 人为抓空，无恢复 | 失败 | 8.8 秒 |
