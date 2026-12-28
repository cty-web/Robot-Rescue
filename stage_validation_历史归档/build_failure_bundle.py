"""Bundle replay videos with exact original logs and replay diagnostics."""
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VIDEOS = ROOT / "failure_videos"
ARCHIVE = ROOT / "失败案例视频和日志.zip"
EXPECTED = {
    "block_miss_seed0", "block_miss_seed2",
    "bottle_miss_seed0", "bottle_miss_seed1", "bottle_miss_seed2", "bottle_miss_seed7",
    "block_normal_seed20", "block_normal_seed30", "block_fixed_v1_seed20",
    "block_fixed_v2_seed20", "block_fixed_v2_seed30", "bottle_init_seed5",
}


def main():
    entries = []
    for ident in sorted(EXPECTED):
        folder = VIDEOS / ident
        data = json.loads((folder / "replay_result.json").read_text())
        video = folder / data.get("video", "missing.mp4")
        if not video.is_file():
            raise FileNotFoundError(video)
        probe = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                         "-of", "default=noprint_wrappers=1:nokey=1", str(video)], text=True)
        duration = float(probe.strip())
        sources = folder / "original_logs"
        sources.mkdir(exist_ok=True)
        for i, source in enumerate(data["sources"], 1):
            shutil.copyfile(ROOT / source, sources / f"source_{i}.json")
        entries.append((ident, data, duration))

    notes = [
        "# 失败案例视频和日志", "",
        "视频为按原种子与配置重新运行生成，不是历史运行的原始录像。",
        "每个目录内 replay_result.json 为这次重放结果，original_logs 为之前保存的原始日志。",
        "画面左侧为头部相机，右侧为观察相机；以 10 帧/秒采样展示，不含规划等待的真实墙钟时间。", "",
        "GRASP FAULT OPEN 表示测试人为将首次夹爪闭合改成保持张开；NORMAL 和 FIXED 未注入该扰动。",
        "INIT 是环境稳定性检查，不是机器人操作或抓取失败。V1/V2 使用不同固定预算。", "",
        "| 重放目录 | 任务 | 种子 | 条件 | 重放结果 | 时长 |",
        "| --- | --- | ---: | --- | --- | ---: |",
    ]
    labels = {"miss": "人为抓空，无恢复", "normal": "不扰动，专家动作", "fixed": "不扰动，固定预算", "init": "初始化稳定性检查"}
    for ident, d, duration in entries:
        outcome = "成功" if d.get("task_success") is True else "失败" if d.get("task_success") is False else "初始化中止/无评分"
        notes.append(f"| [{ident}]({ident}/replay.mp4) | {d['task']} | {d['seed']} | {labels[d['mode']]} | {outcome} | {duration:.1f} 秒 |")
    (VIDEOS / "README.md").write_text("\n".join(notes) + "\n")
    with zipfile.ZipFile(ARCHIVE, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.write(VIDEOS / "README.md", "README.md")
        for ident, _, _ in entries:
            folder = VIDEOS / ident
            for path in [folder / "replay.mp4", folder / "replay_result.json", *sorted((folder / "original_logs").glob("*.json"))]:
                bundle.write(path, path.relative_to(VIDEOS))
    print(f"{len(entries)} videos checked; archive: {ARCHIVE}")


if __name__ == "__main__":
    main()
