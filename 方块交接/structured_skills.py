"""Minimal allowlisted executor for development, not a complete policy interface.

The caller supplies a task-defined target and arm, not arbitrary simulator IDs.
Execution feedback says only that commands returned or stopped; it is not a
physical grasp/success result. Planner details and state stay inside executor.
"""

TARGETED = {'move_to_pregrasp', 'move_to_grasp', 'lift'}
UNTARGETED = {'open_gripper', 'return_to_start', 'close_gripper'}
MAX_ACTIONS = 8


def validate_actions(actions):
    if type(actions) is not list or not 1 <= len(actions) <= MAX_ACTIONS:
        raise ValueError('actions must be a nonempty list of at most 8 entries')
    for action in actions:
        if type(action) is not dict or type(action.get('skill')) is not str:
            raise ValueError('invalid action')
        name = action['skill']
        if name in TARGETED:
            if set(action) != {'skill', 'target'} or action['target'] != 'current_target':
                raise ValueError('invalid target or arguments')
        elif name in UNTARGETED:
            if set(action) != {'skill'}:
                raise ValueError('invalid arguments')
        else:
            raise ValueError('unknown skill')
    for i, action in enumerate(actions):
        if action['skill'] == 'move_to_pregrasp' and (i + 1 == len(actions) or actions[i + 1]['skill'] != 'move_to_grasp'):
            raise ValueError('pregrasp must be immediately followed by grasp')
        if action['skill'] == 'move_to_grasp' and (i == 0 or actions[i - 1]['skill'] != 'move_to_pregrasp'):
            raise ValueError('grasp must immediately follow pregrasp')
    return [dict(a) for a in actions]


class Executor:
    def __init__(self, task, arm):
        self.task, self.arm = task, arm
        self.pending_grasp = None

    def _move(self, action):
        if not self.task.plan_success or self.task.move(action) is not True or not self.task.plan_success:
            raise RuntimeError('executor unavailable')

    def execute(self, actions, on_action=None, on_error=None):
        actions = validate_actions(actions)  # reject whole request before any movement
        self.pending_grasp = None  # never reuse a previous plan
        completed = 0
        for action in actions:
            name = action['skill']
            try:
                self._execute_one(name)
                completed += 1
                if on_action:
                    on_action(name, 'returned')
            except Exception as exc:
                if on_error:
                    on_error(name, exc)  # privileged evaluator only
                self.pending_grasp = None
                if on_action:
                    on_action(name, 'stopped')
                return {'status': 'stopped', 'completed_actions': completed}
        self.pending_grasp = None
        return {'status': 'returned', 'completed_actions': completed}

    def _execute_one(self, name):
        task, arm = self.task, self.arm
        if not task.plan_success:
            raise RuntimeError('executor unavailable')
        if name == 'open_gripper':
            self.pending_grasp = None
            self._move(task.open_gripper(arm))
        elif name == 'return_to_start':
            self.pending_grasp = None
            self._move(task.back_to_origin(arm))
        elif name == 'move_to_pregrasp':
            self.pending_grasp = None
            # RoboTwin supplies object-relative contact templates, EE transform,
            # gripper conventions and candidate pose selection.
            pre, grasp = task.choose_grasp_pose(task.box, arm_tag=arm, pre_dis=0.07,
                                                target_dis=0.0, contact_point_id=[0, 1, 2, 3])
            if pre is None or grasp is None:
                raise RuntimeError('no candidate')
            self._move(task.move_to_pose(arm, pre))
            self.pending_grasp = grasp
        elif name == 'move_to_grasp':
            if self.pending_grasp is None:
                raise RuntimeError('pregrasp required in this sequence')
            from envs.utils import Action
            self._move((arm, [Action(arm, 'move', target_pose=self.pending_grasp,
                                     constraint_pose=[1, 1, 1, 0, 0, 0])]))
            self.pending_grasp = None
        elif name == 'close_gripper':
            self._move(task.close_gripper(arm))
        elif name == 'lift':
            self.pending_grasp = None
            self._move(task.move_by_displacement(arm, z=0.1))
