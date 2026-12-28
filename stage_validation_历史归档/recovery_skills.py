"""Candidate recovery skills for a missed initial grasp, executed in simulation.

This module belongs on the privileged executor side. It accesses simulator
state through RoboTwin's grasp planner. The caller must enforce the shared
physical-step budget and must not forward planner or ground-truth details to a
high-level policy.
"""


class RecoveryUnavailable(RuntimeError):
    """The current executor cannot safely start or continue this skill."""


def _move_checked(task, action):
    if task.move(action) is not True or not task.plan_success:
        raise RecoveryUnavailable("Recovery action planning or execution failed")


def regrasp_after_miss(task, task_name, arm):
    """Open, return to the start pose, and replan a grasp of the current object.

    Preconditions: the initial grasp was missed, the object is unheld and
    reachable, the given arm is the initial grasp arm, and plan_success is true.
    No episode reset, object teleport, or planner-success flag clearing occurs.
    Success is not returned to the high-level: a separate monitor/evaluator
    must inspect subsequent observations/outcomes. Physics budget enforcement
    belongs to the executor that calls this function.
    """
    if task_name not in ("handover_block", "adjust_bottle"):
        raise ValueError("Unsupported task")
    if not task.plan_success:
        raise RecoveryUnavailable("Planner is in a failed state")

    _move_checked(task, task.open_gripper(arm))
    _move_checked(task, task.back_to_origin(arm))
    if task_name == "handover_block":
        action = task.grasp_actor(task.box, arm_tag=arm, pre_grasp_dis=0.07,
                                  grasp_dis=0.0, contact_point_id=[0, 1, 2, 3])
    else:
        action = task.grasp_actor(task.bottle, arm_tag=arm, pre_grasp_dis=0.1)
    _move_checked(task, action)














def wait_for_block_stability(task, *, max_steps=5000, window_steps=125,
                             stable_windows=3, max_translation=0.001,
                             max_rotation_radians=0.0174533, diagnostics=None):
    """Wait for three consecutive 0.5 s pose-stable windows, without resets.

    Pose is privileged executor-side state. Timeout is an experiment safeguard,
    not a claim about how real blocks or another simulator should behave.
    """
    import numpy as np
    from pose_stability import pose_change
    from transforms3d.quaternions import quat2mat

    def transform():
        p = task.box.get_pose()
        t = np.eye(4)
        t[:3, :3] = quat2mat(p.q)
        t[:3, 3] = p.p
        return t

    if max_steps <= 0 or window_steps <= 0 or stable_windows <= 0:
        raise ValueError("Invalid stability wait parameters")
    last = transform()
    consecutive = 0
    window_distance = window_angle = 0.0
    if diagnostics is not None:
        diagnostics.update(window_steps=window_steps, required_stable_windows=stable_windows,
                           translation_limit_m=max_translation,
                           rotation_limit_rad=max_rotation_radians,
                           max_wait_steps=max_steps, windows=[])
    for i in range(1, max_steps + 1):
        task.scene.step()
        current = transform()
        distance, angle = pose_change(last, current)
        window_distance = max(window_distance, distance)
        window_angle = max(window_angle, angle)
        if i % window_steps:
            continue
        consecutive = consecutive + 1 if window_distance <= max_translation and window_angle <= max_rotation_radians else 0
        if diagnostics is not None:
            diagnostics["windows"].append({"step": i, "max_translation_m": window_distance,
                                           "max_rotation_rad": window_angle, "consecutive": consecutive})
            diagnostics["wait_steps"] = i
        if consecutive >= stable_windows:
            if diagnostics is not None:
                diagnostics["stable"] = True
            return
        last = current
        window_distance = window_angle = 0.0
    if diagnostics is not None:
        diagnostics["stable"] = False
    raise RecoveryUnavailable("Block did not settle within the stability wait limit")




def _move_slowly(task, action, slow_factor, *, slow_gripper=False):
    """Execute an existing planned action with time-stretched arm trajectories."""
    import numpy as np

    original_dense = task.take_dense_action

    def slow_dense(control_seq, save_freq=-1):
        slowed = dict(control_seq)
        for key in ("left_arm", "right_arm"):
            path = control_seq[key]
            if path is None:
                continue
            positions = np.asarray(path["position"])
            velocities = np.asarray(path["velocity"])
            if len(positions) < 2:
                continue
            old_t = np.arange(len(positions), dtype=np.float64)
            new_t = np.linspace(0, len(positions) - 1, len(positions) * slow_factor)
            stretched = dict(path)
            stretched["position"] = np.column_stack([np.interp(new_t, old_t, positions[:, j]) for j in range(positions.shape[1])])
            stretched["velocity"] = np.column_stack([np.interp(new_t, old_t, velocities[:, j]) for j in range(velocities.shape[1])]) / slow_factor
            slowed[key] = stretched
        if slow_gripper:
            for key in ("left_gripper", "right_gripper"):
                grip = control_seq[key]
                if grip is None:
                    continue
                values = np.asarray(grip["result"], dtype=np.float64)
                old_t = np.arange(len(values), dtype=np.float64)
                new_t = np.linspace(0, len(values) - 1, len(values) * slow_factor)
                stretched = dict(grip)
                stretched["result"] = np.interp(new_t, old_t, values)
                stretched["num_step"] = len(stretched["result"])
                stretched["per_step"] = grip["per_step"] / slow_factor
                slowed[key] = stretched
        return original_dense(slowed, save_freq=save_freq)

    task.take_dense_action = slow_dense
    try:
        _move_checked(task, action)
    finally:
        task.take_dense_action = original_dense
