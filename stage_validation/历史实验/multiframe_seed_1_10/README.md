# 种子 1–10 多帧架构运行记录

每个种子独立运行，初始方块横躺；高层通过 DeepSeek API 接收近期多帧。下表保留停止状态，不分析失败原因。

录像从场景初始化后开始，以每 25 物理步采样一帧、10 帧/秒播放，不包含模型请求和规划等待的真实时间。

| 种子 | 停止状态 | 最终任务判定 | 高层判断次数 | 恢复次数 | 录像 | 记录 |
| --- | --- | --- | ---: | ---: | --- | --- |
| 1 | `movement_or_planning_stopped` | 未成功 | 3 | 3 | [视频](seed_1/episode.mp4) | [结果](seed_1/result.json) |
| 2 | `movement_or_planning_stopped` | 未成功 | 1 | 1 | [视频](seed_2/episode.mp4) | [结果](seed_2/result.json) |
| 3 | `movement_or_planning_stopped` | 未成功 | 2 | 2 | [视频](seed_3/episode.mp4) | [结果](seed_3/result.json) |
| 4 | `executor_error` | 未成功 | 1 | 1 | [视频](seed_4/episode.mp4) | [结果](seed_4/result.json) |
| 5 | `movement_or_planning_stopped` | 未成功 | 3 | 3 | [视频](seed_5/episode.mp4) | [结果](seed_5/result.json) |
| 6 | `movement_or_planning_stopped` | 未成功 | 1 | 1 | [视频](seed_6/episode.mp4) | [结果](seed_6/result.json) |
| 7 | `movement_or_planning_stopped` | 未成功 | 3 | 3 | [视频](seed_7/episode.mp4) | [结果](seed_7/result.json) |
| 8 | `executor_error` | 未成功 | 1 | 1 | [视频](seed_8/episode.mp4) | [结果](seed_8/result.json) |
| 9 | `executor_error` | 未成功 | 1 | 1 | [视频](seed_9/episode.mp4) | [结果](seed_9/result.json) |
| 10 | `executor_error` | 未成功 | 1 | 1 | [视频](seed_10/episode.mp4) | [结果](seed_10/result.json) |
