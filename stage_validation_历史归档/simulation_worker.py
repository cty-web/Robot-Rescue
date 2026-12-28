"""Privileged simulation worker. Never send state, diagnostics or scores over IPC."""
import json
import random
import time
import traceback
from pathlib import Path


class BudgetExceeded(Exception):
    pass


class BudgetScene:
    def __init__(self, scene):
        self.scene = scene
        self.steps = 0
        self.budget = None

    def step(self):
        if self.budget is not None and self.steps >= self.budget:
            raise BudgetExceeded()
        self.scene.step()
        self.steps += 1

    def __getattr__(self, name):
        return getattr(self.scene, name)


def worker_main(pipe, seed, output_root, budgets):
    # These privileged objects are created only in the worker process.
    import yaml
    import handover_stages as expert
    from envs.handover_block import handover_block
    from envs.utils import ArmTag

    out = Path(output_root) / f"seed_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((expert.ROBOTWIN / "env_cfg/task_config/demo_clean.yml").read_text())
    robot_dir = expert.ROBOTWIN / "assets/embodiments/aloha-agilex"
    robot_cfg = yaml.safe_load((robot_dir / "config.yml").read_text())
    cfg.update(task_name="handover_block", task_config="fixed_budget_development",
        left_robot_file=str(robot_dir), right_robot_file=str(robot_dir),
        left_embodiment_config=robot_cfg, right_embodiment_config=robot_cfg,
        dual_arm_embodied=True, render_freq=0, collect_data=False, save_data=False,
        need_plan=True, save_path=str(out))
    random.seed(seed)
    task = handover_block()
    record = {"seed": seed, "purpose": "development fixed-budget run; privileged evaluator record",
              "uses_simulator_state": True, "stages": []}
    initialized = False
    start = time.monotonic()
    try:
        task.setup_demo(now_ep_num=0, seed=seed, **cfg)
        initialized = True
        task.scene = BudgetScene(task.scene)
        grasp_arm = ArmTag("left" if task.box.get_pose().p[0] < 0 else "right")
        place_arm = grasp_arm.opposite
        expert.snapshot(task, out / "00_initial.png")
        for idx, (stage, fn) in enumerate(expert.STAGES, 1):
            request = pipe.recv()
            if request != {"type": "run_stage", "stage": stage}:
                raise ValueError("Unexpected stage request")
            budget = budgets[stage]
            task.scene.steps = 0
            task.scene.budget = budget
            diagnostic = {"stage": stage, "budget_steps": budget}
            try:
                fn(task, grasp_arm, place_arm)
                diagnostic["executor_status"] = "returned"
            except BudgetExceeded:
                diagnostic["executor_status"] = "budget_exhausted"
            except RuntimeError as exc:
                diagnostic["executor_status"] = "executor_failed"
                diagnostic["error"] = str(exc)
            diagnostic["active_steps"] = task.scene.steps
            # Fixed transition: advance exactly the remaining physical steps,
            # with the last controller targets held, even when the call failed.
            while task.scene.steps < budget:
                task.scene.step()
            diagnostic["total_steps"] = task.scene.steps
            task.scene.budget = None
            diagnostic.update(expert.snapshot(task, out / f"{idx:02d}_{stage}.png"))
            record["stages"].append(diagnostic)
            # No planner status, pose, image, error, completion or score is sent.
            pipe.send({"type": "budget_elapsed", "stage": stage, "budget_steps": budget})
        if pipe.recv() != {"type": "finish"}:
            raise ValueError("Unexpected final request")
        record["task_success"] = bool(task.check_success())
    except Exception:
        record["worker_error"] = traceback.format_exc()
        raise
    finally:
        record["elapsed_seconds"] = round(time.monotonic() - start, 3)
        if initialized:
            task.scene = task.scene.scene
            task.close_env()
        (out / "evaluator.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
        pipe.close()
