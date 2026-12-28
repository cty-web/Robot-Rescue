"""Development-only paired validation of a controlled gripper-actuation miss.

Each condition gets an independent initialization of the same seed. There is
never a reset between the fault, optional recovery, and final task execution.
Results contain privileged diagnostics and are not high-level observations.
"""
import argparse
import json
import random
import sys
import time
import traceback
from pathlib import Path

import handover_stages as expert
from envs.adjust_bottle import adjust_bottle
from envs.handover_block import handover_block
from envs.utils import ArmTag
from simulation_worker import BudgetExceeded, BudgetScene
from recovery_skills import regrasp_after_miss
from PIL import Image
import yaml

TASKS = {"handover_block": handover_block, "adjust_bottle": adjust_bottle}
CONDITIONS = ("normal", "miss_no_recovery", "miss_recovery")


def setup(task_name, seed, out):
    cfg = yaml.safe_load((expert.ROBOTWIN / "env_cfg/task_config/demo_clean.yml").read_text())
    robot_dir = expert.ROBOTWIN / "assets/embodiments/aloha-agilex"
    robot_cfg = yaml.safe_load((robot_dir / "config.yml").read_text())
    cfg.update(task_name=task_name, task_config="recovery_development",
               left_robot_file=str(robot_dir), right_robot_file=str(robot_dir),
               left_embodiment_config=robot_cfg, right_embodiment_config=robot_cfg,
               dual_arm_embodied=True, render_freq=0, collect_data=False,
               save_data=False, need_plan=True, save_path=str(out))
    random.seed(seed)
    task = TASKS[task_name]()
    try:
        task.setup_demo(now_ep_num=0, seed=seed, **cfg)
    except Exception:
        # The scene may have been created before the stability check failed.
        if hasattr(task, "scene"):
            task.close_env()
        raise
    return task


def get_actor_arm(task_name, task):
    if task_name == "handover_block":
        return task.box, ArmTag("left" if task.box.get_pose().p[0] < 0 else "right")
    return task.bottle, ArmTag("right" if task.qpose_tag == 1 else "left")


def check_move(task, *actions):
    if task.move(*actions) is not True or not task.plan_success:
        raise RuntimeError("Action planning or execution failed")


def initial_grasp(task, task_name, actor, arm, disable_gripper):
    kw = {"arm_tag": arm, "pre_grasp_dis": 0.07 if task_name == "handover_block" else 0.1}
    if task_name == "handover_block":
        kw.update(grasp_dis=0.0, contact_point_id=[0, 1, 2, 3])
    action = task.grasp_actor(actor, **kw)
    if disable_gripper:
        closes = [a for a in action[1] if a.action == "gripper"]
        if len(closes) != 1 or closes[0].target_gripper_pos != 0.0:
            raise RuntimeError("Expected exactly one normal gripper-close action")
        # Fixed actuation fault: the close command remains fully open. Object
        # pose, task physics and all other planned motion are left untouched.
        closes[0].target_gripper_pos = 1.0
    check_move(task, action)


def lift(task, task_name, arm):
    args = {"z": 0.1}
    if task_name == "adjust_bottle":
        args["move_axis"] = "arm"
    check_move(task, task.move_by_displacement(arm, **args))


def finish(task, task_name, arm):
    if task_name == "handover_block":
        expert.handover(task, arm, arm.opposite)
        expert.place(task, arm, arm.opposite)
    else:
        target = task.right_target_pose if str(arm) == "right" else task.left_target_pose
        check_move(task, task.place_actor(task.bottle, target_pose=target, arm_tag=arm,
                   functional_point_id=0, pre_dis=0.0, is_open=False))


def observe(task, actor, output, label):
    Image.fromarray(task.get_obs()["observation"]["head_camera"]["rgb"]).save(output / f"{label}.png")
    return [float(x) for x in actor.get_pose().p]


def run_one(task_name, seed, condition, out, max_steps):
    out.mkdir(parents=True, exist_ok=True)
    task = None
    record = {"task": task_name, "seed": seed, "condition": condition,
              "purpose": "development-only privileged evaluation",
              "fault": "initial gripper-close replaced with open" if condition != "normal" else None,
              "maximum_physics_steps": max_steps, "stages": []}
    t0 = time.monotonic()
    try:
        task = setup(task_name, seed, out)
        actor, arm = get_actor_arm(task_name, task)
        task.scene = BudgetScene(task.scene)
        task.scene.budget = max_steps
        record["arm"] = str(arm)
        record["initial_object_position"] = observe(task, actor, out, "00_initial")

        def run_stage(name, fn):
            start_steps = task.scene.steps
            entry = {"name": name}
            record["stages"].append(entry)
            print(f"{task_name} seed={seed} {condition}: {name}", flush=True)
            try:
                fn()
                entry["returned"] = True
            except Exception as exc:
                entry.update(returned=False, error=f"{type(exc).__name__}: {exc}")
                raise
            finally:
                entry["physics_steps"] = task.scene.steps - start_steps

        run_stage("initial_grasp", lambda: initial_grasp(task, task_name, actor, arm, condition != "normal"))
        before = observe(task, actor, out, "01_after_grasp")
        run_stage("initial_lift", lambda: lift(task, task_name, arm))
        after = observe(task, actor, out, "02_after_initial_lift")
        lift_delta = after[2] - before[2]
        record["first_lift_object_delta_z_m"] = lift_delta
        # Independent development diagnostic: object center rises at least 5 cm.
        record["first_lift_object_raised_5cm"] = bool(lift_delta >= 0.05)
        if condition == "miss_recovery":
            run_stage("regrasp", lambda: regrasp_after_miss(task, task_name, arm))
            before = observe(task, actor, out, "03_after_regrasp")
            run_stage("recovery_lift", lambda: lift(task, task_name, arm))
            after = observe(task, actor, out, "04_after_recovery_lift")
            record["recovery_lift_object_delta_z_m"] = after[2] - before[2]
            record["recovery_lift_object_raised_5cm"] = bool(after[2] - before[2] >= 0.05)
        run_stage("finish_task", lambda: finish(task, task_name, arm))
        record["final_object_position"] = observe(task, actor, out, "05_final")
        record["task_success"] = bool(task.check_success())
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()
    finally:
        record["elapsed_seconds"] = round(time.monotonic() - t0, 3)
        if task is not None:
            # Score the actual final simulator state even if planning failed.
            if "task_success" not in record:
                try:
                    record["task_success"] = bool(task.check_success())
                except Exception as exc:
                    record["scoring_error"] = f"{type(exc).__name__}: {exc}"
            if isinstance(task.scene, BudgetScene):
                record["total_physics_steps"] = task.scene.steps
                task.scene = task.scene.scene
            task.close_env()
        (out / "result.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    p.add_argument("--max-steps", type=int, default=20000)
    p.add_argument("--output", type=Path, default=expert.ROOT / "stage_validation/recovery_validation")
    args = p.parse_args()
    if args.max_steps <= 0:
        p.error("--max-steps must be positive")
    results = []
    for task in args.tasks:
        for seed in args.seeds:
            for condition in args.conditions:
                out = args.output.resolve() / task / f"seed_{seed}" / condition
                results.append(run_one(task, seed, condition, out, args.max_steps))
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)
    # Preserve negative outcomes as valid experimental observations. Nonzero
    # means the recovery criterion was not met, not that output was discarded.
    requested = [r for r in results if r["condition"] == "miss_recovery"]
    return 0 if all(r.get("first_lift_object_raised_5cm") is False and
                    r.get("recovery_lift_object_raised_5cm") and r.get("task_success")
                    for r in requested) else 1


if __name__ == "__main__":
    sys.exit(main())
