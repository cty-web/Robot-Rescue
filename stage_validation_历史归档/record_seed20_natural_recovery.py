"""Record one natural seed-20 failure followed by a manual recovery call.

No action disturbance, phase budget, episode reset, or planner flag reset is
introduced. This is a development demonstration, not a high-level policy run.
"""
import json
import subprocess
import time
import traceback

import handover_stages as expert
import validate_recovery as validation
from record_failure_cases import VideoScene
from recovery_skills import regrasp_after_miss

OUT = expert.ROOT / "stage_validation" / "seed20_natural_recovery"
HANDOVER_LABEL = "5. ORIGINAL HANDOVER"
STOP_IF_RECOVERY_LIFT_FAILED = False


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    result = {
        "task": "handover_block", "seed": 20,
        "purpose": "manual recovery development demonstration",
        "artificial_disturbance": False, "physical_step_budget": None,
        "recovery_trigger": "manually scheduled after the first lift; no high-level detector",
        "reset_during_episode": False, "planner_flag_forcibly_cleared": False,
        "stages": [],
    }
    task = scene = actor = arm = None
    t0 = time.monotonic()
    try:
        task = validation.setup("handover_block", 20, OUT)
        actor, arm = validation.get_actor_arm("handover_block", task)
        scene = VideoScene(task.scene, task, OUT / "raw.mp4")
        task.scene = scene
        # None explicitly leaves the physics-step limiter disabled.
        scene.budget = None
        scene.label = "SEED 20 - NO INJECTED FAULT"
        scene.capture()
        result["arm"] = str(arm)
        result["initial_object_position"] = [float(x) for x in actor.get_pose().p]

        def stage(name, label, fn):
            entry = {"name": name, "start_step": scene.total_steps}
            result["stages"].append(entry)
            scene.label = label
            print(f"seed 20: {name}", flush=True)
            try:
                fn()
                entry["status"] = "returned"
            except Exception as exc:
                entry.update(status="error", error=f"{type(exc).__name__}: {exc}")
                raise
            finally:
                entry["steps"] = scene.total_steps - entry["start_step"]
                entry["object_position"] = [float(x) for x in actor.get_pose().p]
                entry["planner_success"] = bool(task.plan_success)
                scene.capture()

        stage("initial_grasp", "1. ORIGINAL GRASP - NO FAULT INJECTED",
              lambda: validation.initial_grasp(task, "handover_block", actor, arm, False))
        before_lift = float(actor.get_pose().p[2])
        stage("initial_lift", "2. ORIGINAL LIFT", lambda: validation.lift(task, "handover_block", arm))
        result["first_lift_object_delta_z_m"] = float(actor.get_pose().p[2]) - before_lift
        result["initial_grasp_appears_failed"] = result["first_lift_object_delta_z_m"] < 0.05

        stage("regrasp", "3. MANUALLY CALL REGRASP",
              lambda: regrasp_after_miss(task, "handover_block", arm))
        before_recovery_lift = float(actor.get_pose().p[2])
        stage("recovery_lift", "4. LIFT AFTER REGRASP",
              lambda: validation.lift(task, "handover_block", arm))
        result["recovery_lift_object_delta_z_m"] = float(actor.get_pose().p[2]) - before_recovery_lift
        if STOP_IF_RECOVERY_LIFT_FAILED and result["recovery_lift_object_delta_z_m"] < 0.05:
            raise RuntimeError("Development evaluator: object was not raised after recovery; stopping")
        stage("handover", HANDOVER_LABEL, lambda: expert.handover(task, arm, arm.opposite))
        stage("place", "6. ORIGINAL PLACE", lambda: expert.place(task, arm, arm.opposite))
        result["task_success"] = bool(task.check_success())
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
        if task is not None:
            try:
                result["task_success"] = bool(task.check_success())
            except Exception as scoring_exc:
                result["scoring_error"] = f"{type(scoring_exc).__name__}: {scoring_exc}"
    finally:
        result["elapsed_wall_seconds"] = round(time.monotonic() - t0, 3)
        if scene is not None:
            result["physics_steps"] = scene.total_steps
            scene.label = "FINAL STATE - SUCCESS" if result.get("task_success") else "FINAL STATE - NOT COMPLETED"
            try:
                for _ in range(10):
                    scene.capture()
            finally:
                result["frames"] = scene.frames
                scene.close_video()
                task.scene = scene.scene
        if task is not None:
            task.close_env()
        (OUT / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    if scene is None or scene.frames == 0:
        raise SystemExit("No video frames recorded")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(OUT / "raw.mp4"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(OUT / "seed20_recovery.mp4")], check=True)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    # A failed recovery is a valid observation and still yields a video.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
