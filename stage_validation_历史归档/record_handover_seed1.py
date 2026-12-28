"""Record a fresh replay of the seed-1 missed-grasp/no-recovery scenario."""
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

import handover_stages as expert
import validate_recovery as validation
from simulation_worker import BudgetScene


OUT = expert.ROOT / "stage_validation" / "seed1_video"
EVERY = 25
FPS = 10.0  # 250 physics steps/second divided by 25 sampled steps/frame.


class RecordingScene(BudgetScene):
    def __init__(self, scene, task):
        super().__init__(scene)
        self.task = task
        self.label = "INITIAL STATE"
        self.writer = None
        self.frames = 0

    def capture(self):
        self.task._update_render()
        self.task.cameras.update_picture()
        head = self.task.cameras.get_rgb()["head_camera"]["rgb"]
        observer = self.task.cameras.get_observer_rgb()
        frame = np.concatenate([head, observer], axis=1)
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        cv2.rectangle(frame, (0, 0), (640, 50), (20, 20, 20), -1)
        cv2.putText(frame, "HEAD CAMERA", (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        cv2.putText(frame, "OBSERVER CAMERA", (328, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        cv2.putText(frame, self.label, (8, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        if self.writer is None:
            self.writer = cv2.VideoWriter(str(OUT / "seed1_replay_raw.mp4"),
                                          cv2.VideoWriter_fourcc(*"mp4v"), FPS, (640, 240))
            if not self.writer.isOpened():
                raise RuntimeError("Unable to open video writer")
        self.writer.write(frame)
        self.frames += 1

    def step(self):
        super().step()
        if self.steps % EVERY == 0:
            self.capture()

    def close_video(self):
        if self.writer is not None:
            self.writer.release()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    result = {"task": "handover_block", "seed": 1, "condition": "miss_no_recovery",
              "description": "fresh replay, not the original recording",
              "fault": "initial gripper-close command held open", "stages": []}
    task = None
    scene = None
    try:
        task = validation.setup("handover_block", 1, OUT)
        actor, arm = validation.get_actor_arm("handover_block", task)
        scene = RecordingScene(task.scene, task)
        task.scene = scene
        scene.budget = 20000
        scene.capture()

        def run_stage(name, label, fn):
            scene.label = label
            start = scene.steps
            print(f"Recording: {name}", flush=True)
            fn()
            result["stages"].append({"name": name, "steps": scene.steps - start})
            scene.capture()

        run_stage("initial_grasp", "1. GRASP - GRIPPER HELD OPEN",
                  lambda: validation.initial_grasp(task, "handover_block", actor, arm, True))
        before = float(actor.get_pose().p[2])
        run_stage("initial_lift", "2. LIFT AFTER MISSED GRASP",
                  lambda: validation.lift(task, "handover_block", arm))
        result["first_lift_object_delta_z_m"] = float(actor.get_pose().p[2]) - before
        run_stage("handover", "3. ORIGINAL HANDOVER - NO RECOVERY",
                  lambda: expert.handover(task, arm, arm.opposite))
        run_stage("place", "4. ORIGINAL PLACE - NO RECOVERY",
                  lambda: expert.place(task, arm, arm.opposite))
        result["task_success"] = bool(task.check_success())
        scene.label = "FINAL STATE"
        for _ in range(10):
            scene.capture()
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if scene is not None:
            result["physics_steps"] = scene.steps
            result["frames"] = scene.frames
            scene.close_video()
            task.scene = scene.scene
        if task is not None:
            task.close_env()
        (OUT / "replay_result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    if scene is None or scene.frames == 0:
        raise SystemExit("No video frames were recorded")
    # Use H.264 for broad playback support; retain the raw file for inspection.
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(OUT / "seed1_replay_raw.mp4"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(OUT / "seed1_replay.mp4")], check=True)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0 if result.get("task_success") else 1


if __name__ == "__main__":
    raise SystemExit(main())
