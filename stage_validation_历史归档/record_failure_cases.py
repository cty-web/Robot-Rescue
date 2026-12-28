"""Replay and record every distinct failed development configuration.

Videos are new simulations, not recordings of the original episodes. A JSON
sidecar records actual outcome and all source logs. Diagnostic information is
not passed to an agent.
"""
import argparse
import json
import subprocess
import traceback
from pathlib import Path

import cv2
import numpy as np

import handover_stages as expert
import validate_recovery as validation
from envs._base_task import Base_Task
from simulation_worker import BudgetExceeded, BudgetScene

ROOT = expert.ROOT / "stage_validation"
OUT = ROOT / "failure_videos"
EVERY = 25
FPS = 10.0
CASES = [
    {"id": "block_miss_seed0", "task": "handover_block", "seed": 0, "mode": "miss", "sources": ["recovery_validation/handover_block/seed_0/miss_no_recovery/result.json", "recovery_validation_repeat/handover_block/seed_0/miss_no_recovery/result.json"]},
    {"id": "block_miss_seed2", "task": "handover_block", "seed": 2, "mode": "miss", "sources": ["recovery_validation/handover_block/seed_2/miss_no_recovery/result.json"]},
    *[{"id": f"bottle_miss_seed{s}", "task": "adjust_bottle", "seed": s, "mode": "miss", "sources": [f"recovery_validation/adjust_bottle/seed_{s}/miss_no_recovery/result.json"]} for s in (0, 1, 2, 7)],
    {"id": "block_normal_seed20", "task": "handover_block", "seed": 20, "mode": "normal", "sources": ["profile/seed_20/result.json"]},
    {"id": "block_normal_seed30", "task": "handover_block", "seed": 30, "mode": "normal", "sources": ["diagnostics/seed_30/result.json"]},
    {"id": "block_fixed_v1_seed20", "task": "handover_block", "seed": 20, "mode": "fixed", "budgets": [1400, 300, 2300, 1150], "sources": ["fixed_runs/seed_20/evaluator.json"]},
    {"id": "block_fixed_v2_seed20", "task": "handover_block", "seed": 20, "mode": "fixed", "budgets": [2450, 500, 2350, 1150], "sources": ["fixed_runs_v2/seed_20/evaluator.json"]},
    {"id": "block_fixed_v2_seed30", "task": "handover_block", "seed": 30, "mode": "fixed", "budgets": [2450, 500, 2350, 1150], "sources": ["fixed_runs_v2/seed_30/evaluator.json"]},
    {"id": "bottle_init_seed5", "task": "adjust_bottle", "seed": 5, "mode": "init", "sources": [f"recovery_validation/adjust_bottle/seed_5/{c}/result.json" for c in ("normal", "miss_no_recovery", "miss_recovery")]},
]


class VideoScene(BudgetScene):
    def __init__(self, scene, task, path):
        super().__init__(scene)
        self.task, self.path = task, path
        self.writer, self.label = None, "INITIAL STATE"
        self.frames, self.total_steps = 0, 0

    def capture(self):
        self.task._update_render()
        self.task.cameras.update_picture()
        head = self.task.cameras.get_rgb()["head_camera"]["rgb"]
        observer = self.task.cameras.get_observer_rgb()
        frame = cv2.cvtColor(np.concatenate([head, observer], axis=1), cv2.COLOR_RGB2BGR)
        cv2.rectangle(frame, (0, 0), (640, 50), (20, 20, 20), -1)
        cv2.putText(frame, "HEAD CAMERA", (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        cv2.putText(frame, "OBSERVER CAMERA", (328, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        cv2.putText(frame, self.label[:75], (8, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        cv2.rectangle(frame, (0, 222), (640, 240), (20, 20, 20), -1)
        cv2.putText(frame, f"REPLAY: {self.path.parent.name}", (8, 236),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        if self.writer is None:
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (640, 240))
            if not self.writer.isOpened():
                raise RuntimeError("Video writer did not open")
        self.writer.write(frame)
        self.frames += 1

    def step(self):
        super().step()
        self.total_steps += 1
        if self.total_steps % EVERY == 0:
            self.capture()

    def close_video(self):
        if self.writer is not None:
            self.writer.release()


def replay(case):
    directory = OUT / case["id"]
    directory.mkdir(parents=True, exist_ok=True)
    raw, final = directory / "raw.mp4", directory / "replay.mp4"
    result = {**case, "description": "New replay, not the original episode", "stages": []}
    task, scene = None, None
    original_check = Base_Task.check_stable
    init_state = {}
    try:
        if case["mode"] == "init":
            def record_check(t):
                rec = VideoScene(t.scene, t, raw)
                init_state["scene"] = rec
                t.scene = rec
                rec.label = "INITIALIZATION: STABILITY CHECK"
                try:
                    rec.capture()
                    return original_check(t)
                finally:
                    rec.capture()
                    t.scene = rec.scene
            Base_Task.check_stable = record_check

        task = validation.setup(case["task"], case["seed"], directory)
        actor, arm = validation.get_actor_arm(case["task"], task)
        scene = VideoScene(task.scene, task, raw)
        task.scene = scene
        scene.budget = 20000
        scene.capture()
        result["arm"] = str(arm)

        def run_stage(name, fn):
            scene.label = name.upper().replace("_", " ")
            before = scene.total_steps
            entry = {"name": name}
            result["stages"].append(entry)
            try:
                fn()
                entry["status"] = "returned"
            except Exception as exc:
                entry.update(status="error", error=f"{type(exc).__name__}: {exc}")
                raise
            finally:
                entry["steps"] = scene.total_steps - before
                scene.capture()

        if case["mode"] == "fixed":
            for (name, fn), budget in zip(expert.STAGES, case["budgets"]):
                scene.steps = 0
                scene.budget = budget
                scene.label = f"{name.upper()} - FIXED BUDGET {budget}"
                before = scene.total_steps
                status = "returned"
                try:
                    fn(task, arm, arm.opposite)
                except BudgetExceeded:
                    status = "budget_exhausted"
                except RuntimeError:
                    status = "planner_failed"
                active = scene.total_steps - before
                while scene.steps < budget:
                    scene.step()
                result["stages"].append({"name": name, "status": status, "budget": budget, "active_steps": active})
                scene.label = f"{name.upper()} - {status.upper()}"
                scene.capture()
            scene.budget = None
        else:
            is_miss = case["mode"] == "miss"
            run_stage("grasp_fault_open" if is_miss else "grasp_normal",
                      lambda: validation.initial_grasp(task, case["task"], actor, arm, is_miss))
            before_z = float(actor.get_pose().p[2])
            run_stage("lift", lambda: validation.lift(task, case["task"], arm))
            result["first_lift_delta_z_m"] = float(actor.get_pose().p[2]) - before_z
            if case["task"] == "handover_block":
                run_stage("handover", lambda: expert.handover(task, arm, arm.opposite))
                run_stage("place", lambda: expert.place(task, arm, arm.opposite))
            else:
                run_stage("finish", lambda: validation.finish(task, case["task"], arm))
        result["task_success"] = bool(task.check_success())
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
        if task is not None:
            try:
                result["task_success"] = bool(task.check_success())
            except Exception as score_exc:
                result["scoring_error"] = str(score_exc)
    finally:
        Base_Task.check_stable = original_check
        if scene is None:
            scene = init_state.get("scene")
        if scene is not None:
            scene.label = "FINAL STATE - SEE RESULT JSON"
            try:
                for _ in range(10):
                    scene.capture()
            except Exception as exc:
                result["final_frame_error"] = f"{type(exc).__name__}: {exc}"
            result["physics_steps"], result["frames"] = scene.total_steps, scene.frames
            scene.close_video()
        if task is not None:
            if isinstance(task.scene, VideoScene):
                task.scene = task.scene.scene
            task.close_env()
    if scene is not None and scene.frames:
        try:
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(final)], check=True)
            result["video"] = "replay.mp4"
        except Exception as exc:
            result["video_error"] = f"{type(exc).__name__}: {exc}"
    (directory / "replay_result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: result.get(k) for k in ("id", "task_success", "error", "frames", "video", "video_error")}, ensure_ascii=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", nargs="+", choices=[x["id"] for x in CASES])
    args = parser.parse_args()
    selected = [c for c in CASES if not args.case or c["id"] in args.case]
    results = [replay(c) for c in selected]
    return 0 if all(r.get("video") for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
