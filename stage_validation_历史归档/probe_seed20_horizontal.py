"""Privileged development diagnostics for the naturally toppled seed-20 block."""
import json
import time
import traceback

import numpy as np
import transforms3d as t3d
import handover_stages as expert
import validate_recovery as validation

OUT = expert.ROOT / "stage_validation" / "horizontal_grasp" / "probe"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    task = None
    data = {"task": "handover_block", "seed": 20, "disturbance": False,
            "reset_during_episode": False, "candidates": []}
    try:
        task = validation.setup("handover_block", 20, OUT)
        actor, arm = validation.get_actor_arm("handover_block", task)
        validation.initial_grasp(task, "handover_block", actor, arm, False)
        validation.lift(task, "handover_block", arm)
        pose = actor.get_pose()
        data["fallen_pose"] = {"position": pose.p.tolist(), "quaternion_wxyz": pose.q.tolist()}
        data["object_axis_world"] = t3d.quaternions.quat2mat(pose.q)[:, 2].tolist()
        validation.check_move(task, task.open_gripper(arm))
        validation.check_move(task, task.back_to_origin(arm))
        data["home_ee_pose"] = list(map(float, task.robot.get_left_ee_pose()))
        plan = task.robot.left_plan_path if str(arm) == "left" else task.robot.right_plan_path
        for point_id in range(len(actor.config["contact_points_pose"])):
            candidate = {"contact_point_id": point_id}
            data["candidates"].append(candidate)
            try:
                contact = actor.get_contact_point(point_id, "list")
                pre = task.get_grasp_pose(actor, arm, contact_point_id=point_id, pre_dis=0.07)
                candidate["contact_world"] = contact
                candidate["pre_pose"] = pre
                if pre is None:
                    candidate["error"] = "no pre-grasp pose"
                    continue
                goal = np.asarray(pre, dtype=np.float64).copy()
                mat = t3d.quaternions.quat2mat(goal[3:])
                goal[:3] += np.array([0.07, 0, 0]) @ np.linalg.inv(mat)
                candidate["goal_pose"] = goal.tolist()
                candidate["approach_direction"] = mat[0].tolist()
                a = plan(pre)
                b = plan(goal.tolist())
                candidate["home_to_pre_status"] = a.get("status")
                candidate["home_to_goal_status"] = b.get("status")
            except Exception as exc:
                candidate["error"] = f"{type(exc).__name__}: {exc}"
            print(json.dumps(candidate, ensure_ascii=False), flush=True)
    except Exception:
        data["error"] = traceback.format_exc()
    finally:
        if task is not None:
            task.close_env()
        (OUT / "result.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    return 0 if "error" not in data else 1


if __name__ == "__main__":
    raise SystemExit(main())
