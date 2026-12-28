"""Split the RoboTwin handover expert into four sequential development stages.

This is an expert-based interface validation, not a B1 evaluation. The executor
and diagnostics access simulator state. No resets occur between stages.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN = ROOT / "RoboTwin"
os.chdir(ROBOTWIN)
sys.path.insert(0, str(ROBOTWIN))

import yaml
from PIL import Image
from envs.handover_block import handover_block
from envs.utils import ArmTag


def move_checked(task, *actions):
    result = task.move(*actions)
    if result is not True or not task.plan_success:
        raise RuntimeError("Expert action planning/execution failed")


def grasp(task, grasp_arm, place_arm):
    move_checked(task, task.grasp_actor(task.box, arm_tag=grasp_arm,
        pre_grasp_dis=0.07, grasp_dis=0.0, contact_point_id=[0, 1, 2, 3]))


def lift(task, grasp_arm, place_arm):
    move_checked(task, task.move_by_displacement(grasp_arm, z=0.1))


def handover(task, grasp_arm, place_arm):
    move_checked(task, task.place_actor(task.box, target_pose=task.block_middle_pose,
        arm_tag=grasp_arm, functional_point_id=0, pre_dis=0, dis=0,
        is_open=False, constrain="free"))
    move_checked(task, task.grasp_actor(task.box, arm_tag=place_arm,
        pre_grasp_dis=0.07, grasp_dis=0.0, contact_point_id=[4, 5, 6, 7]))
    move_checked(task, task.open_gripper(grasp_arm))
    move_checked(task, task.move_by_displacement(grasp_arm, z=0.1, move_axis="arm"))


def place(task, grasp_arm, place_arm):
    move_checked(task, task.back_to_origin(grasp_arm), task.place_actor(
        task.box, target_pose=task.target_box.get_functional_point(1, "pose"),
        arm_tag=place_arm, functional_point_id=0, pre_dis=0.05, dis=0.,
        constrain="align", pre_dis_axis="fp"))


STAGES = [("grasp", grasp), ("lift", lift), ("handover", handover), ("place", place)]


class CountingScene:
    """Count task-level scene steps, including dual-arm motions."""
    def __init__(self, scene):
        self.scene = scene
        self.steps = 0

    def step(self):
        self.scene.step()
        self.steps += 1

    def __getattr__(self, name):
        return getattr(self.scene, name)


def snapshot(task, path):
    Image.fromarray(task.get_obs()["observation"]["head_camera"]["rgb"]).save(path)
    return {"box_position": [float(x) for x in task.box.get_pose().p],
            "plan_success": bool(task.plan_success)}


def run(seed, output):
    output.mkdir(parents=True, exist_ok=True)
    args = yaml.safe_load((ROBOTWIN / "env_cfg/task_config/demo_clean.yml").read_text())
    robot_dir = ROBOTWIN / "assets/embodiments/aloha-agilex"
    robot_cfg = yaml.safe_load((robot_dir / "config.yml").read_text())
    args.update(task_name="handover_block", task_config="stage_validation",
        left_robot_file=str(robot_dir), right_robot_file=str(robot_dir),
        left_embodiment_config=robot_cfg, right_embodiment_config=robot_cfg,
        dual_arm_embodied=True, render_freq=0, collect_data=False, save_data=False,
        need_plan=True, save_path=str(output))
    random.seed(seed)
    task = handover_block()
    result = {"task": "handover_block", "seed": seed,
        "purpose": "normal-scene expert-stage development validation; not B1",
        "uses_simulator_state": True, "stages": []}
    start = time.monotonic()
    initialized = False
    try:
        task.setup_demo(now_ep_num=0, seed=seed, **args)
        initialized = True
        task.scene = CountingScene(task.scene)
        grasp_arm = ArmTag("left" if task.box.get_pose().p[0] < 0 else "right")
        place_arm = grasp_arm.opposite
        result["grasp_arm"] = str(grasp_arm)
        result["initial"] = snapshot(task, output / "00_initial.png")
        for i, (name, fn) in enumerate(STAGES, 1):
            stage = {"name": name, "called": True}
            result["stages"].append(stage)
            stage_start = time.monotonic()
            step_start = task.scene.steps
            print(f"seed={seed} stage={name} started", flush=True)
            try:
                fn(task, grasp_arm, place_arm)
                stage["call_returned"] = True
                stage.update(snapshot(task, output / f"{i:02d}_{name}.png"))
            except Exception as exc:
                stage.update(call_returned=False, error=f"{type(exc).__name__}: {exc}")
                raise
            finally:
                stage["seconds"] = round(time.monotonic() - stage_start, 3)
                stage["physics_steps"] = task.scene.steps - step_start
            print(f"seed={seed} stage={name} returned", flush=True)
        result["task_success"] = bool(task.check_success())
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        result["seconds"] = round(time.monotonic() - start, 3)
        if initialized:
            task.scene = task.scene.scene
            task.close_env()
        (output / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--output", type=Path, default=ROOT / "stage_validation/results")
    args = parser.parse_args()
    results = [run(seed, args.output / f"seed_{seed}") for seed in args.seeds]
    print(json.dumps(results, indent=2, ensure_ascii=False), flush=True)
    return 0 if all(r.get("task_success") and len(r["stages"]) == 4 for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
