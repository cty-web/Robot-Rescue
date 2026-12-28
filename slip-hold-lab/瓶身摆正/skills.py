"""Executor-side, parameterized RoboTwin adjust_bottle skills.

The caller selects the arm and decides when to observe or recover. This module
does not inspect task success or make decisions from the privileged state.
"""

import math

PARAMETERS = {
    "grasp": {"pre_grasp_distance_m": (0.1, 0.02, 0.15),
              "grasp_distance_m": (0.0, 0.0, 0.05)},
    "lift": {"distance_m": (0.1, 0.02, 0.2)},
    "move_by": {"x_m": (0.0, -0.2, 0.2), "y_m": (0.0, -0.2, 0.2),
                "z_m": (0.0, -0.2, 0.2)},
    "open_gripper": {"position": (1.0, 0.0, 1.0)},
    "close_gripper": {"position": (0.0, 0.0, 1.0)},
    "return_to_start": {},
    "adjust_to_target": {"pre_distance_m": (0.0, 0.0, 0.15),
                         "distance_m": (0.02, 0.0, 0.05)},
    "wait": {"steps": (125, 1, 1000)},
}
TARGETED = {"grasp", "lift", "adjust_to_target"}
MAX_ACTIONS = 8


def validate_actions(actions):
    """Validate and copy an entire action list before executing any part.

    Distances are metres; wait steps count simulator physics steps. The target
    is the task-defined bottle, not an arbitrary simulator object identifier.
    """
    if not isinstance(actions, list) or len(actions) > MAX_ACTIONS:
        raise ValueError("actions must be a list containing at most 8 skills")
    result = []
    for action in actions:
        if not isinstance(action, dict):
            raise ValueError("each action must be an object")
        name = action.get("skill")
        if not isinstance(name, str) or name not in PARAMETERS:
            raise ValueError("unknown skill")
        allowed = {"skill", *PARAMETERS[name]}
        if name in TARGETED:
            allowed.add("target")
            if action.get("target") != "current_target":
                raise ValueError("target must be current_target")
        if set(action) - allowed:
            raise ValueError("unknown skill parameter")
        for key, (_, minimum, maximum) in PARAMETERS[name].items():
            if key not in action:
                continue
            value = action[key]
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or not minimum <= value <= maximum):
                raise ValueError("invalid " + key)
            if key == "steps" and not isinstance(value, int):
                raise ValueError("steps must be an integer")
        result.append(dict(action))
    return result


class SkillExecutionError(RuntimeError):
    """A skill did not return normally; later skills must not run."""


class SkillExecutor:
    """Perform explicit skills on the current simulator state; no reset.

    Arm is selected by the caller using a task-defined legal rule; it is not
    selected here from object pose. Planner internals stay inside the executor.
    """

    def __init__(self, task, arm, *, interrupt_exceptions=()):
        if str(arm) not in ("left", "right"):
            raise ValueError("arm must be left or right")
        if (not isinstance(interrupt_exceptions, tuple) or
                any(not isinstance(cls, type) or not issubclass(cls, Exception)
                    for cls in interrupt_exceptions)):
            raise ValueError("interrupt_exceptions must be a tuple of exception types")
        self.task, self.arm = task, arm
        self.interrupt_exceptions = interrupt_exceptions

    def _move(self, action):
        if self.task.move(action) is not True or not self.task.plan_success:
            raise SkillExecutionError("motion planning or execution failed")

    def execute(self, action):
        action = validate_actions([action])[0]
        try:
            self._execute_validated(action)
        except SkillExecutionError:
            raise
        except Exception as exc:
            if isinstance(exc, self.interrupt_exceptions):
                raise
            # Planner exceptions can contain target poses; never expose those
            # details through the public skill feedback.
            raise SkillExecutionError("skill execution interrupted") from None

    def _execute_validated(self, action):
        name = action["skill"]
        args = {key: action.get(key, spec[0]) for key, spec in PARAMETERS[name].items()}
        task, arm = self.task, self.arm
        if not task.plan_success:
            raise SkillExecutionError("planner is in a failed state")
        if name == "grasp":
            self._move(task.grasp_actor(task.bottle, arm_tag=arm,
                pre_grasp_dis=args["pre_grasp_distance_m"], grasp_dis=args["grasp_distance_m"]))
        elif name == "lift":
            # Matches adjust_bottle.play_once: arm-axis retreat, not world Z.
            self._move(task.move_by_displacement(arm, z=args["distance_m"], move_axis="arm"))
        elif name == "move_by":
            self._move(task.move_by_displacement(arm, x=args["x_m"], y=args["y_m"], z=args["z_m"]))
        elif name == "open_gripper":
            self._move(task.open_gripper(arm, pos=args["position"]))
        elif name == "close_gripper":
            self._move(task.close_gripper(arm, pos=args["position"]))
        elif name == "return_to_start":
            self._move(task.back_to_origin(arm))
        elif name == "adjust_to_target":
            target = task.right_target_pose if str(arm) == "right" else task.left_target_pose
            self._move(task.place_actor(task.bottle, target_pose=target, arm_tag=arm,
                functional_point_id=0, pre_dis=args["pre_distance_m"],
                dis=args["distance_m"], is_open=False))
        elif name == "wait":
            for _ in range(args["steps"]):
                task.scene.step()

    def execute_sequence(self, actions, after_skill=None):
        """Execute in order; stop on exception or when after_skill returns False.

        The optional callback runs only after a skill returns, allowing the
        caller to observe and cancel the remaining (now stale) instructions.
        Return the number completed. Callers can instead invoke execute() one
        action at a time to manage sampling, budgets and sequence updates.
        """
        validated = validate_actions(actions)
        completed = 0
        for action in validated:
            self.execute(action)
            completed += 1
            if after_skill is not None and after_skill(dict(action)) is False:
                break
        return completed
