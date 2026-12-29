"""Parameterized handover-block skills built on RoboTwin's native actions."""

from collections import deque
from contextlib import contextmanager
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import transforms3d as t3d

from envs.utils import Action

# ALOHA fl_link4/6 contact was measured near +93 degrees of fl_joint5.
LEFT_WRIST_LIMIT_DEG = 90.


def left_wrist_safe(names, positions, diagnostics):
    if 'fl_joint5' not in names:
        return True
    samples = np.asarray(positions)[:, names.index('fl_joint5')]
    peak = float(np.rad2deg(np.max(np.abs(samples))))
    diagnostics['peak_wrist_bend_deg'] = peak
    if not peak <= LEFT_WRIST_LIMIT_DEG:
        diagnostics['rejected'] = 'left_wrist_bend'
        return False
    return True


# Each value is (default, minimum, maximum); enum and target are handled below.
NUMERIC = {
    'grasp': {'pre_grasp_distance_m': (0.07, 0.02, 0.15),
              'grasp_distance_m': (0.0, 0.0, 0.05)},
    'small_end_grasp': {'pre_grasp_distance_m': (0.07, 0.02, 0.15),
                        'end_offset_fraction': (0.7, 0.5, 0.9),
                        'approach_angle_deg': (0.0, 0.0, 90.0)},
    'single_finger_hook': {'distance_m': (.16, .02, .20), 'approach_angle_deg': (35., 20., 55.)},
    'check_grasp': {}, 'recover_dropped': {}, 'recover_slipping': {}, 'recover_giver_retreat': {},
    'align_held_x': {}, 'right_upright': {}, 'prepare_right_regrasp': {},
    'lift': {'distance_m': (0.1, 0.02, 0.2)},
    'move_by': {'x_m': (0.0, -0.2, 0.2), 'y_m': (0.0, -0.2, 0.2),
                'z_m': (0.0, -0.2, 0.2)},
    'open_gripper': {'position': (1.0, 0.0, 1.0)},
    'close_gripper': {'position': (0.0, 0.0, 1.0)},
    'retreat_gripper': {'distance_m': (0.10, 0.02, 0.20),
                        'lift_m': (0.10, 0.02, 0.20)},
    'pull_toward_camera': {'distance_m': (0.10, 0.01, 0.20)},
    'wait': {'steps': (125, 1, 1000)},
    'return_to_start': {}, 'handover': {}, 'handover_adjust': {'left_shift_m': (0., 0., 0.15),
        'front_angle_deg': (22.5, 0., 45.)},
    'handover_transfer': {},
    'place': {'yaw_offset_deg': (None, -180.0, 180.0)},
}
TARGETED = {'single_finger_hook', 'grasp', 'small_end_grasp', 'align_held_x', 'lift', 'pull_toward_camera', 'retreat_gripper'}


# Compound recoveries are expanded by the multi-frame controller so each
# intermediate step remains observable and interruptible.
_GRASP_RECOVERY = {
    'pull_distance_m': (.15, .01, .20),
    'approach_angle_deg': NUMERIC['small_end_grasp']['approach_angle_deg'],
}
COMPOUND_RECOVERIES = {
    'recover_grasp_unreachable': _GRASP_RECOVERY,
    'recover_far_object': {**_GRASP_RECOVERY,
                           'hook_distance_m': NUMERIC['single_finger_hook']['distance_m']},
    'recover_lift_unreachable': {'pull_distance_m': (.14, .01, .20)},
}
RIGHT_LIFT = 'recover_right_lift_unreachable'
RIGHT_GRASP = 'recover_right_grasp_unreachable'
RIGHT_HORIZONTAL = 'recover_right_horizontal'
COMPOUND_RECOVERIES.update({
    RIGHT_LIFT: COMPOUND_RECOVERIES['recover_lift_unreachable'],
    RIGHT_GRASP: _GRASP_RECOVERY,
    RIGHT_HORIZONTAL: {},
})
SHARED = (TARGETED - {'single_finger_hook'}) | {
    'open_gripper', 'close_gripper', 'return_to_start', 'check_grasp', 'move_by'}
NUMERIC.update(COMPOUND_RECOVERIES)


def recovery_steps(action, grasp, lift):
    """Validate the entire expansion before the first physical action."""
    action = validate_actions([action])[0]
    name = action['skill']
    params = {k: action.get(k, spec[0]) for k, spec in COMPOUND_RECOVERIES[name].items()}
    right = name in (RIGHT_LIFT, RIGHT_GRASP, RIGHT_HORIZONTAL)
    if right:
        grasp = dict(grasp, arm='right', contact='end')
        lift = dict(lift, arm='right')
    if name == RIGHT_HORIZONTAL:
        # The controller consumes the lift as the grasp probe and keeps place final.
        return validate_actions([dict(skill='prepare_right_regrasp'), grasp, lift,
            dict(skill='align_held_x', arm='right', target='current_target'),
            dict(skill='right_upright'), dict(skill='place')])
    pull = dict(skill='pull_toward_camera', target='current_target', distance_m=params['pull_distance_m'])
    if name in ('recover_lift_unreachable', RIGHT_LIFT):
        steps = [dict(skill='check_grasp'), pull, lift]
        return validate_actions([dict(step, arm='right') for step in steps] if right else steps)
    steps = []
    if name == 'recover_far_object':
        steps.append(dict(skill='single_finger_hook', target='current_target',
                          distance_m=params['hook_distance_m']))
    steps.extend([dict(skill='small_end_grasp', target='current_target',
                       approach_angle_deg=params['approach_angle_deg']),
                  pull, dict(skill='retreat_gripper', target='current_target'), grasp])
    if right:
        steps.insert(0, dict(skill='prepare_right_regrasp'))
        steps = [dict(step, arm='right') if step['skill'] in SHARED else step for step in steps]
        steps.insert(2, dict(skill='check_grasp', arm='right'))
    return validate_actions(steps)


class PlanningFailure(RuntimeError):
    """The motion planner did not find a path for the current request."""


class RightGripFailure(RuntimeError):
    """A right grasp prerequisite failed. Never pull on this failure."""


class NoSmallEndPath(PlanningFailure):
    """No small-end approach was executed, so alternate positioning is possible."""


def validate_actions(actions):
    """Validate the whole model-proposed sequence before any action begins."""
    if not isinstance(actions, list) or len(actions) > 8:
        raise ValueError('actions must be a list of at most 8 skills')
    validated = []
    for action in actions:
        if not isinstance(action, dict) or action.get('skill') not in NUMERIC:
            raise ValueError('unknown or invalid skill')
        name = action['skill']
        if (name in COMPOUND_RECOVERIES or name in ('recover_slipping', 'recover_giver_retreat')) and len(actions) != 1:
            raise ValueError('a compound recovery must be the only requested action')
        allowed = {'skill', *NUMERIC[name]}
        if name in SHARED:
            allowed.add('arm')
            if action.get('arm', 'left') not in ('left', 'right'):
                raise ValueError('invalid arm')
            if name == 'grasp' and action.get('arm') == 'right' and action.get('contact', 'end') != 'end':
                raise ValueError('right grasp requires contact=end')
        if name in TARGETED:
            allowed.add('target')
            if action.get('target') != 'current_target':
                raise ValueError('target must be current_target')
        if name == 'grasp':
            allowed.add('contact')
            if action.get('contact', 'side') not in ('side', 'end', 'nearest'):
                raise ValueError('contact must be side, end, or nearest')
        if name == 'pull_toward_camera' and 'distance_m' not in action:
            raise ValueError('pull_toward_camera requires distance_m')
        if action.keys() - allowed:
            raise ValueError('unknown skill parameter')
        for key, (_, low, high) in NUMERIC[name].items():
            if key in action:
                value = action[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
                    raise ValueError('invalid ' + key)
                if key == 'steps' and not isinstance(value, int):
                    raise ValueError('steps must be an integer')
        validated.append(dict(action))
    return validated


class SkillExecutor:
    """One skill at a time; task.move remains available for monitor wrapping."""

    def __init__(self, task, arm):
        self.task, self.arm = task, arm
        self.offset_case = None
        self.handover_ready = False
        self.receiver_angle = 0.
        self.direct_right = False
        self.failed_receiver_angles = set()
        self.vertical_only = False
        self.grasp_search_diagnostics = {}
        self.horizontal_left_grasp = False
        self.drop_arm = None
        self.drop_pull = False
        self.right_independent = False
        self.drop_lift_distance = .1
        self._reserved_grasp = None

    @contextmanager
    def _using_arm(self, side):
        # Keep the original giver/receiver relationship outside a single skill.
        original = self.arm
        if side != str(original):
            self.arm = getattr(original, "opposite", side)
        try:
            yield
        finally:
            self.arm = original

    def _move(self, *actions):
        if (self.drop_arm or self.right_independent or str(self.arm) == 'right') and len(actions) == 1:
            arm, moves = actions[0]
            if len(moves) == 1 and moves[0].action == 'move':
                with self._using_arm(str(arm)):
                    log = {}
                    paths = self._plan_chain([('motion', moves[0].target_pose,
                                               moves[0].args.get('constraint_pose'))], log)
                    if not paths:
                        raise PlanningFailure('no collision-free ' + str(arm) + ' motion')
                    self._run_chain(paths, log)
                return
        returned = self.task.move(*actions)
        if not self.task.plan_success:
            raise PlanningFailure('motion planning failed')
        if returned is not True:
            raise RuntimeError('motion planning or execution failed')

    def _upper_grip(self, box, axis, diagnostics):
        tcp = np.asarray(self.task.robot.get_left_tcp_pose()[:3])
        offset = float(np.dot(tcp - box.p, axis))
        height = float(tcp[2] - box.p[2])
        diagnostics.update(grip_axis_offset_m=offset, tcp_above_center_m=height)
        if not (height > 1e-6 and offset * axis[2] > 1e-6):
            raise RuntimeError('left grip must be above block center')
        return 1 if offset > 0 else -1

    def _front_target(self, box, lower_point, anchor, rotation, shift):
        """Rotate the grasp rigidly about the lower functional point without moving the scene."""
        task = self.task
        fp = task.box.get_functional_point(lower_point, 'pose')
        delta = rotation @ t3d.quaternions.quat2mat(fp.q).T
        ee = np.asarray(task.robot.get_left_ee_pose())
        pose = np.r_[anchor + delta @ (ee[:3] - fp.p),
                     t3d.quaternions.mat2quat(delta @ t3d.quaternions.quat2mat(ee[3:]))]
        offset = anchor + np.array([-shift, shift, 0.])
        predicted = SimpleNamespace(p=offset + delta @ (box.p - fp.p),
            q=t3d.quaternions.mat2quat(delta @ t3d.quaternions.quat2mat(box.q)))
        contact = task.box.get_contact_point(4 if lower_point == 0 else 0, 'list')
        return pose.tolist(), predicted, offset + delta @ (np.asarray(contact[:3]) - fp.p)

    def _handover_adjust(self, left_shift_m, front_angle_deg):
        """Plan upright first, then tilted targets; verify the settled block axis."""
        task, arm = self.task, self.arm
        robot, side = task.robot, str(arm)
        entity = getattr(robot, f'{side}_entity')
        plan = getattr(robot, f'{side}_plan_path')
        joint_names = [joint.get_name() for joint in entity.get_active_joints()]
        indices = [joint_names.index(name) for name in getattr(robot, f'{side}_arm_joints_name')]
        initial_qpos = np.asarray(entity.get_qpos()).copy()
        base = np.asarray(task.block_middle_pose, dtype=float)
        base_rotation = t3d.quaternions.quat2mat(base[3:])
        held_sign = None
        lower_point = 0
        if side == 'left':
            box = task.box.get_pose()
            grip = self._left_grip_projection(box, t3d.quaternions.quat2mat(box.q)[:, 2])
            if not abs(grip) > 1e-6:
                raise PlanningFailure('cannot distinguish held end for adjustment')
            held_sign = 1 if grip > 0 else -1
            if held_sign < 0:
                # Both functional points have local -Z normals. Flip the target
                # normal as well as changing which end anchors the lower point.
                lower_point = 1
                base_rotation = base_rotation @ np.diag([1., -1., -1.])
        candidates = [(0.0, 0.0)] + [(tilt, direction) for tilt in (5.0, 9.0, 10.0)
                                      for direction in np.arange(8) * np.pi / 4]
        if self.vertical_only:
            candidates = candidates[:1]
        travel_limit_deg = 180.0
        self.handover_adjust_diagnostics = {
            'held_end_sign': held_sign, 'lower_functional_point': lower_point,
            'attempts': [], 'settle_steps': 125, 'joint_travel_limit_deg': travel_limit_deg}
        angle = front_angle_deg if side == 'left' else 0.
        self.receiver_angle = 0.
        self.handover_adjust_diagnostics['front_angle_deg'] = angle
        # A square cross section offers four equivalent side normals.
        angles = list(dict.fromkeys([angle, 15., 30., 10., 40., 5., 45.])) if angle else [0.]
        angles = [a for a in angles if a not in self.failed_receiver_angles]
        self.handover_adjust_diagnostics.update(excluded_angles=sorted(self.failed_receiver_angles),
                                                vertical_only=self.vertical_only)
        names = list(getattr(robot, f'{side}_arm_joints_name'))
        for tilt, direction, angle in ((t, d, a) for t, d in candidates for a in angles):
            yaws = [turn - angle for turn in (0., 90., -90., 180.)] if angle else [0.]
            options = []
            for yaw in yaws:
                predicted = center = None
                axis = [np.cos(direction), np.sin(direction), 0.0]
                rotation = (t3d.axangles.axangle2mat(axis, np.deg2rad(tilt))
                            @ t3d.axangles.axangle2mat([0, 0, 1], np.deg2rad(yaw)) @ base_rotation)
                if angle:
                    pose, predicted, center = self._front_target(box, lower_point, base[:3], rotation, left_shift_m)
                else:
                    target = base[:3].tolist() + t3d.quaternions.mat2quat(rotation).tolist()
                    pose = task.get_place_pose(task.box, target_pose=target, arm_tag=arm,
                                               functional_point_id=lower_point, pre_dis=0, constrain='free')
                path = plan(pose, last_qpos=initial_qpos.copy())
                attempt = {'front_angle_deg': angle, 'target_tilt_deg': tilt, 'yaw_offset_deg': yaw if angle else None, 'tilt_axis_world': axis,
                           'statuses': [str(path.get('status'))]}
                self.handover_adjust_diagnostics['attempts'].append(attempt)
                if path.get('status') != 'Success':
                    continue
                positions = np.asarray(path.get('position'), dtype=float)
                velocities = np.asarray(path.get('velocity'), dtype=float)
                if (positions.ndim != 2 or not len(positions) or positions.shape[1] != len(indices)
                        or velocities.shape != positions.shape or not np.isfinite(positions).all()
                        or not np.isfinite(velocities).all()):
                    attempt['rejected'] = 'invalid_trajectory'
                    continue
                # Count actual commanded travel, including reversals and full turns.
                delta = np.diff(positions, axis=0, prepend=initial_qpos[indices][None, :])
                travel = np.rad2deg(np.abs(delta).sum(axis=0))
                attempt['joint_travel_deg'] = travel.tolist()
                if np.any(travel > travel_limit_deg):
                    attempt['rejected'] = 'joint_travel_limit'
                    continue
                if not left_wrist_safe(names, positions, attempt):
                    continue
                bend = attempt.get('peak_wrist_bend_deg', 0.) if angle else 0.
                options.append(((bend, travel.sum()), yaw, path, predicted, center, attempt))
            feasible = []
            for (bend, travel), yaw, path, predicted, center, attempt in options:
                score = float(bend + travel)
                if angle:
                    forecast = attempt['receiver'] = {}
                    receiver = self._plan_receiver(arm.opposite, center, t3d.quaternions.quat2mat(predicted.q),
                                                   forecast, angle, predicted)
                    if receiver is None:
                        attempt['rejected'] = 'receiver_unreachable'
                        continue
                    score += forecast['score_deg']
                    if not self._pair_clear(path, receiver, attempt, left_shift_m):
                        attempt['rejected'] = 'arm_collision'
                        continue
                attempt['score_deg'] = score
                feasible.append((score, yaw, path, attempt))
            if feasible:
                _, yaw, path, attempt = min(feasible, key=lambda item: item[0])
                attempt['selected'] = True
                if angle:
                    self.handover_adjust_diagnostics.update(selected_yaw_offset_deg=yaw,
                                                           selected_front_angle_deg=angle)
                break
        else:
            raise PlanningFailure('no feasible handover adjustment satisfying arm and orientation limits')

        self.handover_adjust_diagnostics.update(selected_target_tilt_deg=tilt,
            selected_tilt_axis_world=axis, trajectory_steps=len(path['position']))
        # task.move would replan. Feed the checked trajectory to its native execution step.
        controls = dict(left_arm=None, right_arm=None, left_gripper=None, right_gripper=None)
        controls[f'{side}_arm'] = path
        getattr(task, f'{side}_joint_path').append(path)
        if task.take_dense_action(controls) is not True:
            raise RuntimeError('handover adjustment trajectory execution failed')
        diag = self.handover_adjust_diagnostics
        self._verify_adjustment(held_sign, diag)
        if side == 'left' and left_shift_m:
            self._shift_left_arm_xy(left_shift_m, indices, held_sign)
        if angle:
            settled = t3d.quaternions.quat2mat(task.box.get_pose().q)
            faces = self._face_approaches(settled, angle)
            if not faces:
                raise RuntimeError('settled block no longer offers the planned right-front face')
            diag['settled_direction_world'] = faces[0][1].tolist()
            self.receiver_angle = angle
        self.handover_ready = True

    def _verify_adjustment(self, held_sign, diag):
        for _ in range(125):
            self.task.scene.step()
        box = self.task.box.get_pose()
        axis = t3d.quaternions.quat2mat(box.q)[:, 2]
        angle = float(np.degrees(np.arccos(np.clip(abs(axis[2]), 0, 1))))
        diag.update(box_after=np.asarray(box.p).tolist(), axis_after=axis.tolist(), vertical_angle_deg=angle)
        if not angle <= 10.0:
            raise RuntimeError('handover adjustment did not meet verticality tolerance')
        if held_sign is not None and self._upper_grip(box, axis, diag) != held_sign:
            raise RuntimeError('held end changed during adjustment')

    def _shift_left_arm_xy(self, distance, indices, held_sign):
        """Translate the closed left gripper along world -X and +Y before the right arm plans."""
        task, robot = self.task, self.task.robot
        diag = self.handover_adjust_diagnostics
        def separation():
            return float(np.linalg.norm(np.subtract(robot.get_right_tcp_pose()[:3],
                                                     robot.get_left_tcp_pose()[:3])))
        before = np.asarray(diag['box_after'])
        shift = dict(axis_world="-X,+Y", requested_m=distance, requested_delta_m=[-distance, distance, 0.],
                     separation_before_m=separation(),
                     box_before=before.tolist(), vertical_before_deg=diag['vertical_angle_deg'],
                     settle_steps=125)
        diag['left_shift'] = shift
        target = list(task.get_arm_pose(self.arm))
        target[0] -= distance
        target[1] += distance
        qpos = np.asarray(robot.left_entity.get_qpos()).copy()
        path = robot.left_plan_path(target, last_qpos=qpos)
        if not self._check_arm_path(path, qpos[indices], shift, 'shift'):
            raise PlanningFailure('left shift failed: ' + shift['shift_failure'])
        if not left_wrist_safe(robot.left_arm_joints_name, path['position'], shift):
            raise PlanningFailure('left shift exceeds wrist bend limit')
        task.left_joint_path.append(path)
        controls = dict(left_arm=path, right_arm=None, left_gripper=None, right_gripper=None)
        if task.take_dense_action(controls) is not True:
            raise RuntimeError('left shift execution failed')
        self._verify_adjustment(held_sign, diag)
        displacement = np.asarray(diag['box_after']) - before
        shift.update(box_delta_m=displacement.tolist(), separation_after_m=separation())
        if not (displacement[0] < 0 < displacement[1] and
                shift['separation_after_m'] > shift['separation_before_m']):
            raise RuntimeError('diagonal shift failed direction or separation check')

    def _arm_state(self):
        side, robot = str(self.arm), self.task.robot
        entity = getattr(robot, side + '_entity')
        names = [joint.get_name() for joint in entity.get_active_joints()]
        idx = [names.index(n) for n in getattr(robot, side + '_arm_joints_name')]
        return entity, idx, getattr(robot, side + '_plan_path')

    def _clear_path(self, side, path, log, key):
        from collision import arm_clearance
        fixed = 'left' if side == 'right' else 'right'
        robot = self.task.robot
        entity = getattr(robot, fixed + '_entity')
        names = [j.get_name() for j in entity.get_active_joints()]
        idx = [names.index(n) for n in getattr(robot, fixed + '_arm_joints_name')]
        gap = arm_clearance(robot, side, path['position'], np.asarray(entity.get_qpos())[idx])
        log[key + '_arm_gap_m'] = gap
        return gap >= 0.

    def _plan_chain(self, goals, log, start_joints=None, *, guard_pre=False):
        entity, idx, plan = self._arm_state()
        q = np.asarray(entity.get_qpos()).copy()
        if start_joints is not None:
            q[idx] = start_joints
        paths = []
        for key, pose, constraint in goals:
            start = q[idx].copy()
            if guard_pre and not paths:
                from collision import set_block_obstacle
                set_block_obstacle(self.task, self.arm, True)
                try:
                    path = plan(pose, last_qpos=q.copy(), constraint_pose=constraint)
                finally:
                    set_block_obstacle(self.task, self.arm, False)
            else:
                path = plan(pose, last_qpos=q.copy(), constraint_pose=constraint)
            if not self._check_arm_path(path, start, log, key):
                return None
            if (guard_pre or self.drop_arm or self.right_independent or str(self.arm) == 'right') and not self._clear_path(
                    str(self.arm), path, log, key):
                return None
            paths.append((key, start, path))
            q[idx] = path['position'][-1]
        return paths

    def _offset_paths(self, poses, constraints, log):
        # Only replan the chosen nominal grasp, never candidate searches or retries.
        targets = self.offset_case.shifted(poses)
        goals = [('target_' + str(i), target, constraints[i]) for i, target in enumerate(targets)]
        paths = self._plan_chain(goals, log, guard_pre=True)
        if not paths:
            raise PlanningFailure('no feasible collision-free grasp path')
        return paths, targets[-1]

    def _start_offset_motion(self):
        if self.offset_case and self.offset_case.report['status'] == 'planning':
            self.offset_case.report.update(status='executing', triggers=1,
                                           trigger_step=self.task.scene.steps)

    def _run_chain(self, paths, log, settle=0):
        task, side = self.task, str(self.arm)
        entity, idx, _ = self._arm_state()
        for key, start, path in paths:
            actual = np.asarray(entity.get_qpos())[idx]
            error = np.abs(np.rad2deg(actual - start))
            log[key + '_start_error_deg'] = error.tolist()
            if not np.isfinite(error).all() or error.max() > 2.:
                raise PlanningFailure('stale trajectory start: ' + key)
            controls = dict(left_arm=None, right_arm=None, left_gripper=None, right_gripper=None)
            controls[side + '_arm'] = path
            getattr(task, side + '_joint_path').append(path)
            self._start_offset_motion()
            if task.take_dense_action(controls) is not True:
                raise RuntimeError('trajectory execution failed: ' + key)
            if log.get('capture_joint_positions'):
                log[key + '_contacts'] = [dict(bodies=[b.entity.name for b in c.bodies], impulses=[list(map(float, p.impulse)) for p in c.points]) for c in task.scene.get_contacts()]
                log[key + '_target_rad'] = path['position'][-1].tolist()
                log[key + '_before_settle_rad'] = np.asarray(entity.get_qpos())[idx].tolist()
            for _ in range(settle):
                task.scene.step()
            actual = np.asarray(entity.get_qpos())[idx]
            if log.get('capture_joint_positions'):
                log[key + '_actual_rad'] = actual.tolist()
            error = np.abs(np.rad2deg(actual - path['position'][-1]))
            log[key + '_end_error_deg'] = error.tolist()
            if not np.isfinite(error).all() or error.max() > 2.:
                raise RuntimeError('trajectory tracking error: ' + key)

    def check_grasp(self, arm=None):
        """Bilateral simulated contact, used only for recovery before lifting."""
        prefix = 'fl' if str(self.arm if arm is None else arm) == 'left' else 'fr'
        forces = {prefix + '_link7': 0., prefix + '_link8': 0.}
        name = self.task.box.actor.name
        for contact in self.task.scene.get_contacts():
            pair = [body.entity.name for body in contact.bodies]
            if name in pair:
                finger = pair[1 - pair.index(name)]
                if finger in forces:
                    forces[finger] += sum(float(np.linalg.norm(p.impulse)) for p in contact.points)
        bilateral = all(v > 1e-6 for v in forces.values())
        self.grasp_check_diagnostics = dict(impulses=forces, bilateral=bilateral)
        return bilateral

    @staticmethod
    def _hook_goals(center, axis, half, pitch, sign, offset, distance_m):
        # Long axis points towards +X. The far edge is along the +Y normal.
        long = np.array([axis[0], axis[1], 0.])
        if abs(axis[2]) > .2 or abs(axis[0]) < np.cos(np.deg2rad(30)):
            raise PlanningFailure('hook requires a horizontal block near the X axis')
        long /= np.linalg.norm(long)
        if long[0] < 0:
            long *= -1
        far = np.cross([0., 0., 1.], long)
        angle = np.deg2rad(pitch)
        forward = np.cos(angle) * far - np.sin(angle) * np.array([0., 0., 1.])
        jaw = sign * long
        quat = t3d.quaternions.mat2quat(np.column_stack((forward, jaw, np.cross(forward, jaw))))
        # ALOHA fully open inner half-gap and tip-to-wrist distance from URDF.
        edge = center - (offset + .045) * long + half * far - .15557 * forward
        for key, dy, dz in [('over', .025, .074), ('hook', .034, .019), ('engage', -.006, .013),
                            ('draw', -.006-distance_m, .013), ('release', -.006-distance_m, .113)]:
            goal = np.r_[edge + dy * far + [0., 0., dz], quat].tolist()
            yield key, goal, None if key == 'over' else [1,1,1,0,0,0]

    def hook_available(self):
        box = self.task.box.get_pose()
        axis = t3d.quaternions.quat2mat(box.q)[:, 2]
        half = float(self.task.box.config['scale'][0])
        return (str(self.arm) == 'left' and abs(axis[2]) <= .2
                and abs(axis[0]) >= np.cos(np.deg2rad(30))
                and abs(box.p[2] - half - self.task.table.get_pose().p[2]) <= .015)

    def _single_finger_hook(self, distance_m, approach_angle_deg):
        task = self.task
        diag = self.hook_diagnostics = dict(attempts=[])
        if not self.hook_available():
            raise PlanningFailure('left hook requires tabletop block near the X axis')
        half = float(task.box.config['scale'][0])
        self._move(task.open_gripper(self.arm))
        box = task.box.get_pose()
        axis = t3d.quaternions.quat2mat(box.q)[:, 2]
        diag.update(before=box.p.tolist(), axis_before=axis.tolist())
        for offset in (.013, .02):
            for pitch in dict.fromkeys([approach_angle_deg, 35., 40., 45., 30., 50., 25., 55., 20.]):
                for sign in (-1, 1):
                    row = dict(offset_m=offset, pitch_deg=pitch, sign=sign)
                    diag['attempts'].append(row)
                    paths = self._plan_chain(self._hook_goals(box.p, axis, half, pitch, sign,
                                                              offset, distance_m), row)
                    if paths is None:
                        continue
                    row['selected'] = True
                    self._run_chain(paths, row, settle=50)
                    # The draw can rotate the block. Plan home against its new pose.
                    diag['returned_home'] = False
                    self._wait_for_table()
                    home = task.back_to_origin(self.arm)[1][0].target_pose
                    home_paths = self._plan_chain([('hook_home', home, None)], row, guard_pre=True)
                    if not home_paths:
                        raise PlanningFailure('no safe left return path after single-finger hook')
                    self._run_chain(home_paths, row, settle=50)
                    diag['returned_home'] = True
                    after = task.box.get_pose()
                    diag.update(after=after.p.tolist(), axis_after=t3d.quaternions.quat2mat(after.q)[:,2].tolist())
                    return
        raise PlanningFailure('no feasible single-finger hook path')

    def _small_end_grasp(self, pre_grasp_distance_m, end_offset_fraction, approach_angle_deg, preview=False):
        task, arm = self.task, self.arm
        self.small_end_alignment = []
        if not preview:
            self._move(task.open_gripper(arm))
        box = task.box.get_pose()
        rotation = t3d.quaternions.quat2mat(box.q)
        axis = rotation[:, 2]
        horizontal_axis = axis.copy()
        horizontal_axis[2] = 0.0
        if np.linalg.norm(horizontal_axis) < 1e-6:
            raise RuntimeError('small-end grasp requires a nonvertical block')
        horizontal_axis /= np.linalg.norm(horizontal_axis)
        jaw = np.cross([0.0, 0.0, 1.0], horizontal_axis)
        if np.linalg.norm(jaw) < 1e-6:
            raise RuntimeError('small-end horizontal grasp requires a nonvertical block')
        jaw /= np.linalg.norm(jaw)
        center = np.asarray(box.p, dtype=float)
        half_length = float(task.box.config['scale'][2])
        ee = np.asarray(task.get_arm_pose(arm)[:3])
        ends = sorted((1, -1), key=lambda sign: np.linalg.norm(center + sign * half_length * axis - ee))
        for sign in ends:
            angle = np.deg2rad(approach_angle_deg)
            tool_axis = -sign * np.cos(angle) * horizontal_axis + np.array([0.0, 0.0, -np.sin(angle)])
            contact = center + sign * end_offset_fraction * half_length * axis
            for jaw_sign in (1, -1):
                finger_axis = jaw_sign * jaw
                orientation = np.column_stack((tool_axis, finger_axis, np.cross(tool_axis, finger_axis)))
                quat = t3d.quaternions.mat2quat(orientation).tolist()
                grasp = (contact - 0.12 * tool_axis).tolist() + quat
                pre = (contact - (0.12 + pre_grasp_distance_m) * tool_axis).tolist() + quat
                log = {'stage': 'target', 'approach_angle_deg': approach_angle_deg,
                       'target_tcp': contact.tolist(), 'target_ee': grasp}
                self.small_end_alignment.append(log)
                paths = self._plan_chain([('pre', pre, None), ('approach', grasp, None)], log)
                if paths is None:
                    continue
                if preview:
                    return
                self._run_chain(paths, log)
                for _ in range(125):
                    task.scene.step()
                tcp = getattr(task.robot, f'get_{arm}_tcp_pose')()
                end = (np.asarray(task.box.get_pose().p) + sign * half_length
                       * t3d.quaternions.quat2mat(task.box.get_pose().q)[:, 2])
                self.small_end_alignment.append({'stage': 'after_approach_settled',
                                                 'target_tcp_height_m': float(contact[2]),
                                                 'actual_tcp_pose': tcp,
                                                 'actual_minus_target_height_m': float(tcp[2] - contact[2]),
                                                 'current_end_center': end.tolist()})
                self._move(task.close_gripper(arm))
                return
        raise NoSmallEndPath('no feasible small-end grasp approach')

    def _search_downward_grasp(self, contact_ids, pre_distance, grasp_distance):
        task, arm, robot = self.task, self.arm, self.task.robot
        conversion = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]])
        candidates = []
        for contact_id in contact_ids:
            matrix = task.box.get_contact_point(contact_id, 'matrix')
            if matrix is None:
                continue
            pose_matrix = matrix @ conversion
            orientation = pose_matrix[:3, :3]
            pre_pos = pose_matrix[:3, 3] + orientation @ np.array([-0.12 - pre_distance, 0, 0])
            pre = pre_pos.tolist() + t3d.quaternions.mat2quat(orientation).tolist()
            center = task.box.get_contact_point(contact_id, 'list')
            for candidate in robot.create_target_pose_list(pre, center, arm):
                direction = t3d.quaternions.quat2mat(candidate[3:])[:, 0]
                if direction[2] <= -np.cos(np.deg2rad(30)):
                    candidates.append((contact_id, candidate, direction))
        candidates.sort(key=lambda item: item[2][2])
        self.grasp_search_diagnostics['downward_candidates'] = len(candidates)
        self.grasp_search_diagnostics['checked_candidates'] = 0
        for contact_id, pre, direction in candidates:
            self.grasp_search_diagnostics['checked_candidates'] += 1
            goal = (np.asarray(pre[:3]) + (pre_distance - grasp_distance) * direction).tolist() + pre[3:]
            moves = [Action(arm, 'move', target_pose=pre),
                     Action(arm, 'move', target_pose=goal, constraint_pose=[1, 1, 1, 0, 0, 0])]
            if not self._grasp_path_available(moves):
                continue
            self.grasp_search_diagnostics.update(result='found', contact_id=contact_id)
            return arm, moves + [Action(arm, 'close')]
        self.grasp_search_diagnostics['result'] = 'no_feasible_downward_candidate'
        raise PlanningFailure('no feasible downward grasp candidate for horizontal block')

    def _grasp_path_available(self, moves):
        goals = [('move_' + str(i), move.target_pose, move.args.get('constraint_pose'))
                 for i, move in enumerate(moves)]
        self._grasp_paths = self._plan_chain(goals, self.grasp_search_diagnostics)
        return bool(self._grasp_paths)

    def _plan_grasp_group(self, contact, args, horizontal_on_table, preflight):
        task, arm = self.task, self.arm
        try:
            grasp = task.grasp_actor(task.box, arm_tag=arm,
                pre_grasp_dis=args['pre_grasp_distance_m'], grasp_dis=args['grasp_distance_m'],
                contact_point_id=contact)
        except AssertionError as exc:
            if not horizontal_on_table or str(exc) != 'target_pose cannot be None for move action.':
                raise
            self.grasp_search_diagnostics['result'] = 'searching_after_no_original_candidate'
            return self._search_downward_grasp(contact, args['pre_grasp_distance_m'], args['grasp_distance_m'])
        # Keep the upright block in the collision world during transit only.
        # The final approach deliberately brings the open fingers around it.
        if (not horizontal_on_table and str(arm) == 'left' and not self.offset_case
                and args['pre_grasp_distance_m'] > args['grasp_distance_m']):
            attempts = self.grasp_search_diagnostics['upright_attempts'] = []
            for face in [None, *contact]:
                if face is not None:
                    grasp = task.grasp_actor(task.box, arm_tag=arm,
                        pre_grasp_dis=args['pre_grasp_distance_m'], grasp_dis=args['grasp_distance_m'],
                        contact_point_id=[face])
                moves = [item for item in grasp[1] if item.action == 'move']
                if len(moves) != 2:
                    raise PlanningFailure('upright grasp requires pre-grasp and approach')
                goals = [('pre', moves[0].target_pose, moves[0].args.get('constraint_pose')),
                         ('approach', moves[1].target_pose, moves[1].args.get('constraint_pose'))]
                attempt = dict(face=face)
                attempts.append(attempt)
                self._grasp_paths = self._plan_chain(goals, attempt, guard_pre=True)
                if self._grasp_paths:
                    attempt['selected'] = True
                    self.grasp_search_diagnostics['result'] = 'guarded_upright'
                    return grasp
            raise PlanningFailure('no guarded upright grasp path')
        if horizontal_on_table:
            moves = [item for item in grasp[1] if item.action == 'move']
            approach = t3d.quaternions.quat2mat(moves[0].target_pose[3:])[:, 0]
            if approach[2] > -np.cos(np.deg2rad(30)):
                self.grasp_search_diagnostics['result'] = 'searching_after_side_rejected'
            elif preflight and not self._grasp_path_available(moves):
                self.grasp_search_diagnostics['result'] = 'searching_after_path_failure'
            else:
                self.grasp_search_diagnostics['result'] = 'original_candidate'
                return grasp
            return self._search_downward_grasp(contact, args['pre_grasp_distance_m'], args['grasp_distance_m'])
        return grasp

    @staticmethod
    def _face_approaches(block_rotation, angle=0.):
        """Rank inward side normals by angular distance to horizontal world -X."""
        candidates = [(i, sign * block_rotation[:, i]) for i in (0, 1) for sign in (-1, 1)]
        if angle:
            rad = np.deg2rad(angle)
            inward = np.array([-np.cos(rad), np.sin(rad), 0.])
            return [(i, v) for i, v in candidates if v[0] < 0 < v[1]
                    and v @ inward >= np.cos(np.deg2rad(15.))]
        return sorted(candidates, key=lambda item: (item[1][0], abs(item[1][2])))

    @staticmethod
    def _check_arm_path(path, start, log, segment):
        log[segment] = str(path.get('status'))
        if path.get('status') != 'Success':
            log[segment + '_failure'] = path.get('planner_status', 'unknown')
            return False
        q = np.asarray(path.get('position'), dtype=float)
        v = np.asarray(path.get('velocity'), dtype=float)
        if (q.ndim != 2 or not len(q) or q.shape[1] != len(start) or v.shape != q.shape
                or not np.isfinite(q).all() or not np.isfinite(v).all()
                or not np.isfinite(start).all()):
            log[segment + '_failure'] = 'invalid_trajectory'
            return False
        # Include the actual starting state, reversals and any full turns.
        travel = np.degrees(np.abs(np.diff(q, axis=0, prepend=start[None, :])).sum(axis=0))
        log[segment + '_travel_deg'] = travel.tolist()
        if np.any(travel > 180.):
            log[segment + '_failure'] = 'joint_travel_limit'
            return False
        return True

    def _run_receiver_path(self, path, segment):
        task = self.task
        self.handover_transfer_diagnostics.update(phase=segment, **{segment + '_steps': len(path['position'])})
        task.right_joint_path.append(path)
        controls = dict(left_arm=None, left_gripper=None, right_arm=path, right_gripper=None)
        if task.take_dense_action(controls) is not True:
            raise RuntimeError('right arm trajectory execution failed: ' + segment)

    def _check_receiver_gap(self, pre, approach, key):
        from collision import arm_clearance
        entity, idx, _ = self._arm_state()
        q = np.asarray(entity.get_qpos())[idx]
        positions = np.vstack([p['position'] for p in (pre, approach) if p is not None])
        gap = arm_clearance(self.task.robot, 'right', positions, q)
        self.handover_transfer_diagnostics[key] = gap
        if not gap >= 0:
            raise PlanningFailure('receiver trajectory intersects holding arm')

    def _execute_receiver_paths(self, pre, approach, goal, constraint, indices):
        robot = self.task.robot
        diag = self.handover_transfer_diagnostics
        self._start_offset_motion()
        self._run_receiver_path(pre, 'pre')
        qpos = np.asarray(robot.right_entity.get_qpos()).copy()
        actual = qpos[indices]
        expected = np.asarray(pre['position'][-1])
        error = np.degrees(np.abs(actual - expected))
        diag.update(phase='check_pre', expected_pre_rad=expected.tolist(),
                    actual_pre_rad=actual.tolist(), pre_error_deg=error.tolist(),
                    reuse_tolerance_deg=2.0)
        if not np.isfinite(error).all():
            raise PlanningFailure('invalid right arm state after pre-grasp')
        if error.max() > diag['reuse_tolerance_deg']:
            diag.update(phase='replan_approach', approach_source='replanned')
            approach = robot.right_plan_path(goal, last_qpos=qpos, constraint_pose=constraint)
        else:
            diag['approach_source'] = 'preplanned'
        if not self._check_arm_path(approach, actual, diag, 'final_approach'):
            raise PlanningFailure('right arm approach failed: ' + diag['final_approach_failure'])
        if (self.offset_case or self.receiver_angle or diag.get('direct_drop')) and diag['approach_source'] == 'replanned':
            self._check_receiver_gap(None, approach, 'replanned_gap_m')
        self._run_receiver_path(approach, 'approach')

    def _pair_clear(self, left, receiver, diag, shift):
        from collision import arm_clearance
        robot = self.task.robot
        right_q = np.asarray(robot.right_entity.get_qpos())[receiver[-1]]
        gap = arm_clearance(robot, 'left', left['position'], right_q)
        diag['left_path_gap_m'] = gap
        if shift:
            # The receiver is checked again against the measured shifted pose.
            return gap >= 0
        right_path = np.vstack([p['position'] for p in receiver[:2]])
        diag['right_path_gap_m'] = arm_clearance(robot, 'right', right_path, left['position'][-1])
        return gap >= 0 and diag['right_path_gap_m'] >= 0

    def _right_face_grasp(self, other, contacts, block_rotation):
        """Approach normal to a side, closing across the adjacent pair of faces."""
        center = np.asarray(self.task.box.get_contact_point(contacts[0], 'list')[:3], dtype=float)
        paths = self._plan_receiver(other, center, block_rotation, self.handover_transfer_diagnostics,
                                    self.receiver_angle)
        if paths is None:
            raise PlanningFailure('no feasible face-aligned right grasp')
        if self.offset_case:
            _, _, goal, constraint, indices = paths
            diag = self.handover_transfer_diagnostics
            forward = np.asarray(diag['direction_world'])
            pre = (np.asarray(goal[:3]) - .10 * forward).tolist() + goal[3:]
            with self._using_arm('right'):
                chain, goal = self._offset_paths([pre, goal], [None, constraint], diag)
            paths = (chain[0][2], chain[1][2], goal, constraint, indices)
        if self.receiver_angle or self.offset_case:
            self._check_receiver_gap(paths[0], paths[1], 'receiver_gap_m')
        self._execute_receiver_paths(*paths)
        self.handover_transfer_diagnostics['phase'] = 'close_right'
        self._move(self.task.close_gripper(other))

    def _plan_receiver(self, other, center, block_rotation, diag, angle, predicted=None):
        from collision import set_block_obstacle
        task, robot = self.task, self.task.robot
        entity = robot.right_entity
        names = [joint.get_name() for joint in entity.get_active_joints()]
        indices = [names.index(name) for name in robot.right_arm_joints_name]
        attempts = []
        diag.update(phase="plan_receiver", joint_travel_limit_deg=180., face_attempts=attempts, receiving_point=center.tolist(),
                    block_rotation_before=block_rotation.tolist())
        constraint = [1, 1, 1, 0, 0, 0]
        options = []
        names = list(robot.right_arm_joints_name)
        wrist = names.index('fr_joint5') if 'fr_joint5' in names else None
        for face, forward in self._face_approaches(block_rotation, angle):
            # The tool's Y axis is the axis of the two prismatic finger joints.
            lateral = np.cross(forward, block_rotation[:, 2])
            for sign in (1, -1):
                jaw = sign * lateral
                rotation = np.column_stack((forward, jaw, np.cross(forward, jaw)))
                quat = t3d.quaternions.mat2quat(rotation).tolist()
                goal = (center - .12 * forward).tolist() + quat
                pre = (center - .22 * forward).tolist() + quat
                qpos = np.asarray(entity.get_qpos()).copy()
                set_block_obstacle(task, other, True, block_pose=predicted)
                try:
                    path = robot.right_plan_path(pre, last_qpos=qpos)
                finally:
                    set_block_obstacle(task, other, False)
                attempt = dict(direction_world=forward.tolist(), jaw_sign=sign,
                               jaw_axis_local=1 - face, pre=str(path.get('status')))
                attempts.append(attempt)
                if not self._check_arm_path(path, qpos[indices], attempt, 'pre'):
                    continue
                qpos[indices] = path['position'][-1]
                approach = robot.right_plan_path(goal, last_qpos=qpos, constraint_pose=constraint)
                if not self._check_arm_path(approach, qpos[indices], attempt, 'approach'):
                    continue
                bend = 0.
                if wrist is not None:
                    bend = max(float(np.rad2deg(np.abs(p['position'][:, wrist]).max()))
                               for p in (path, approach))
                score = sum(attempt['pre_travel_deg']) + sum(attempt['approach_travel_deg']) + bend
                attempt.update(peak_wrist_bend_deg=bend, score_deg=score)
                options.append((score, attempt, jaw, forward, (path, approach, goal, constraint, indices)))
            if options:
                score, attempt, jaw, forward, paths = min(options, key=lambda item: item[0])
                attempt['selected'] = True
                diag.update(approach_mode='face_aligned', direction_world=forward.tolist(),
                            jaw_world=jaw.tolist(), jaw_axis_local=1 - face, score_deg=score,
                            elevation_deg=float(np.degrees(np.arcsin(np.clip(forward[2], -1, 1)))))
                return paths
        return None

    def _left_grip_projection(self, box, axis):
        # Project the TCP onto the block's long axis, ignoring lateral jaw offset.
        tcp = np.asarray(self.task.robot.get_left_tcp_pose()[:3])
        return float(np.dot(tcp - box.p, axis))

    def retry_adjustment(self, previous, reason):
        """Use the executed plan's angle, which may differ from the requested one."""
        action = dict(previous)
        self.vertical_only = reason == 'tilted'
        if reason in ('receiver_missed', 'grippers_close'):
            if str(self.arm) != 'left':
                raise PlanningFailure('angle reselection requires a right receiver')
            self.failed_receiver_angles.add(self.receiver_angle)
            choices = [a for a in (15., 30., 10., 40., 5., 45., 22.5)
                       if a not in self.failed_receiver_angles]
            if not choices:
                raise PlanningFailure('receiver angle candidates exhausted')
            action['front_angle_deg'] = choices[0]
            if reason == 'grippers_close':
                action['left_shift_m'] = min(.15, action.get('left_shift_m', 0.) + .02)
        # _handover_adjust reads the current grip projection and functional point
        # again, including when the block slid along the giving fingers.
        return action

    # Tilt and translation are independent bounds. A small translation cannot
    # compensate for a block still tipping over, or vice versa.
    settle_position_m = .004
    settle_angle_deg = 4.

    def _wait_for_table(self):
        task = self.task
        window = deque(maxlen=3)
        diag = dict(position_limit_m=self.settle_position_m, angle_limit_deg=self.settle_angle_deg,
                    sample_every=25, window_steps=50, samples=[], outcome='waiting')
        self.last_table_wait = diag
        if getattr(self, '_drop_waits', None) is not None:
            self._drop_waits.append(diag)
        woke_body = False
        for step in range(1, 751):
            task.scene.step()
            if step % 25:
                continue
            sample = dict(step=step, supported=False)
            diag['samples'].append(sample)
            for contact in task.scene.get_contacts():
                names = [b.entity.name for b in contact.bodies]
                if task.box.actor.name not in names:
                    continue
                other = names[1 - names.index(task.box.actor.name)]
                if other in ('fl_link7', 'fl_link8', 'fr_link7', 'fr_link8'):
                    diag['outcome'] = 'finger_contact'
                    raise PlanningFailure('object still in finger contact')
                sample['supported'] |= other == task.table.name
            if not sample['supported']:
                window.clear()
                # Sleeping PhysX bodies may stop reporting contact pairs.
                # Request fresh contacts once, never infer support from sleep.
                if not woke_body and hasattr(task.box.actor, 'find_component_by_type'):
                    from sapien.physx import PhysxRigidDynamicComponent
                    body = task.box.actor.find_component_by_type(PhysxRigidDynamicComponent)
                    if body is not None and body.is_sleeping:
                        body.wake_up()
                        sample['woke_body'] = woke_body = True
                continue
            pose = task.box.get_pose()
            pos = np.array(pose.p, dtype=float)
            quat = np.array(pose.q, dtype=float)
            if not (np.isfinite(pos).all() and np.isfinite(quat).all() and np.linalg.norm(quat) > 1e-8):
                diag['outcome'] = 'invalid_pose'
                raise PlanningFailure('invalid tabletop pose')
            window.append((pos, t3d.quaternions.quat2mat(quat)))
            if len(window) < window.maxlen:
                continue
            # Pairwise range catches a rocking block returning to its start pose.
            distance = max(float(np.linalg.norm(a[0] - b[0])) for a, b in combinations(window, 2))
            angle = max(float(np.degrees(np.arccos(np.clip(
                (np.trace(a[1] @ b[1].T) - 1.) / 2., -1., 1.)))) for a, b in combinations(window, 2))
            score = max(distance / self.settle_position_m, angle / self.settle_angle_deg)
            sample.update(displacement_m=distance, rotation_deg=angle, instability=score)
            if score <= 1.:
                diag['outcome'] = 'ready'
                return
        diag['outcome'] = ('motion_above_limit' if len(window) == window.maxlen
                           else 'insufficient_table_contact')
        raise PlanningFailure('no settled tabletop object: ' + diag['outcome'])

    def stop_motion(self):
        """Discard the last trajectory velocity without changing gripper targets."""
        robot = self.task.robot
        for side in ('left', 'right'):
            q = getattr(robot, f'get_{side}_arm_real_jointState')()[:-1]
            robot.set_arm_joints(q, np.zeros(len(q)), side)

    def _table_support(self):
        task = self.task
        for contact in task.scene.get_contacts():
            if {b.entity.name for b in contact.bodies} == {task.box.actor.name, task.table.name}:
                if any(abs(p.impulse[2]) > 1e-6 for p in contact.points):
                    return True
        return False

    def lower_slipping(self, holder):
        """Lower in limited increments, recomputing clearance after each move."""
        self.handover_ready = False
        task = self.task
        for _ in range(16):
            if self._table_support():
                return
            pose = task.box.get_pose()
            half = np.asarray(task.box.config['scale'])
            bottom = pose.p[2] - np.abs(t3d.quaternions.quat2mat(pose.q)[2]) @ half
            gap = float(bottom - task.table.get_pose().p[2])
            if not np.isfinite(gap) or gap < -.005:
                raise PlanningFailure('invalid clearance for supported release')
            if not self._finger_contact(holder):
                raise PlanningFailure('lost contact during supported descent')
            self._move(task.move_by_displacement(holder, z=-min(.04, max(.001, gap))))
        if not self._table_support():
            raise PlanningFailure('table support not established')

    def _finger_contact(self, holder):
        prefix = 'fl' if str(holder) == 'left' else 'fr'
        for contact in self.task.scene.get_contacts():
            pair = {b.entity.name for b in contact.bodies}
            if self.task.box.actor.name in pair and pair & {prefix + '_link7', prefix + '_link8'}:
                return True
        return False

    def release_supported(self, holder):
        # Inspect support again immediately before issuing the open command.
        if not self._table_support():
            raise PlanningFailure('refusing unsupported release')
        self._open_and_retreat(holder)
        self._recover_dropped(allow_direct=False)

    def withdraw_slipping_receiver(self):
        if not self._finger_contact(self.arm):
            raise PlanningFailure('giving arm lost contact before withdrawal')
        self.handover_ready = False
        self.handover_transfer_diagnostics['phase'] = 'withdrawing_receiver'
        self._open_and_retreat(self.arm.opposite)
        self.handover_transfer_diagnostics['phase'] = 'receiver_withdrawn'

    def _home_after_drop(self, arms):
        from collision import set_block_obstacle
        for arm in arms:
            self._move(self.task.open_gripper(arm))
            set_block_obstacle(self.task, arm, True)
            try:
                self._move(self.task.back_to_origin(arm))
            finally:
                set_block_obstacle(self.task, arm, False)
        self._wait_for_table()

    def _right_grip(self, upright=False):
        """Execution prerequisite, never a visual drop detector."""
        box = self.task.box.get_pose()
        axis = t3d.quaternions.quat2mat(box.q)[:, 2]
        tcp = np.asarray(self.task.robot.get_right_tcp_pose()[:3])
        offset = float((tcp - box.p) @ axis)
        right = self.arm if str(self.arm) == 'right' else self.arm.opposite
        bilateral = self.check_grasp(right)
        self.right_grip_diagnostics = dict(offset_m=offset, axis_z=float(axis[2]),
                                           contacts=self.grasp_check_diagnostics)
        if not bilateral:
            raise RightGripFailure('right bilateral contact not confirmed')
        if not -.10 <= offset <= -.04:
            raise RightGripFailure('wrong right grip region; supported regrasp required')
        if upright and not (axis[2] >= np.cos(np.deg2rad(10)) and tcp[2] < box.p[2]):
            raise PlanningFailure('functional point 0 must face down; retry right_upright')
        return offset

    def _prepare_right_regrasp(self):
        self.direct_right = False
        self._reserved_grasp = None
        if self._finger_contact(self.arm.opposite):
            raise PlanningFailure('left finger contact prevents right regrasp')
        if self._finger_contact(self.arm):
            if not self._table_support():
                self.lower_slipping(self.arm)
            if not self._table_support():
                raise PlanningFailure('cannot release without table support')
        else:
            self._wait_for_table()
        self._home_after_drop((self.arm,))
        if abs(t3d.quaternions.quat2mat(self.task.box.get_pose().q)[2, 2]) >= .45:
            raise PlanningFailure('horizontal regrasp requires flat block')

    @staticmethod
    def _rigid_goal(ee, center, destination, rotation):
        ee = np.asarray(ee)
        return np.r_[destination + rotation @ (ee[:3] - center),
                     t3d.quaternions.mat2quat(rotation @ t3d.quaternions.quat2mat(ee[3:]))].tolist()

    def _upright_goals(self, ee, center, axis):
        # Shortest rotation of signed local +Z onto world +Z, then free world yaw.
        normal = np.cross(axis, [0., 0., 1.])
        length = np.linalg.norm(normal)
        normal = normal / length if length > 1e-8 else np.array([0., 1., 0.])
        pitch = t3d.axangles.axangle2mat(normal, np.arctan2(length, axis[2]))
        table = self.task.table.get_pose().p[2]
        for x, y, height in ((.18, 0., .20), (.12, -.06, .23), (.23, .06, .18)):
            for yaw in (0, -30, 30, -60, 60, -90, 90, 180):
                rotation = t3d.axangles.axangle2mat([0, 0, 1], np.deg2rad(yaw)) @ pitch
                yield self._rigid_goal(ee, center, np.array([x, y, table + height]), rotation)

    def _right_upright(self):
        self.direct_right = False
        self.right_independent = True
        log = self.right_upright_diagnostics = dict(attempts=[])
        self._right_grip()
        if self._table_support():
            raise PlanningFailure('lift before right_upright')
        box = self.task.box.get_pose()
        axis = t3d.quaternions.quat2mat(box.q)[:, 2]
        if abs(axis[2]) < .45 and axis[0] > -np.cos(np.deg2rad(30)):
            raise PlanningFailure('align right grip along X before right_upright')
        ee = self.task.get_arm_pose(self.arm)
        for goal in self._upright_goals(ee, np.asarray(box.p), axis):
            attempt = dict(target=goal)
            log['attempts'].append(attempt)
            paths = self._plan_chain([('upright', goal, None)], attempt)
            if not paths:
                continue
            self._run_chain(paths, attempt, settle=125)
            self._right_grip(upright=True)
            self.direct_right = True
            return
        raise PlanningFailure('no feasible signed right upright pose')

    def _preview_followup(self, goal, box, axis, log):
        """Rank alternatives only. Replan after closing with the measured grasp."""
        lift = np.array([0., 0., self.drop_lift_distance])
        center = np.asarray(box.p) + lift
        raised = np.asarray(goal).copy()
        raised[:3] += lift
        last = self._grasp_paths[-1][2]['position'][-1]
        paths = self._plan_chain([('lift', raised.tolist(), None)], log, last)
        if not paths:
            return 0
        right = str(self.arm) == 'right'
        yaw = (np.pi if right else 0.) - np.arctan2(axis[1], axis[0])
        rotation = t3d.axangles.axangle2mat([0, 0, 1], yaw)
        aligned = self._rigid_goal(raised, center, center, rotation)
        paths = self._plan_chain([('align', aligned, None)], log, paths[-1][2]['position'][-1])
        if not paths:
            return 1
        if right:
            goals = self._upright_goals(aligned, center, rotation @ axis)
        else:
            # Representative left handover pose with FP0 at block_middle_pose.
            anchor = np.asarray(self.task.block_middle_pose[:3]) + [0., 0., .10]
            goals = [self._rigid_goal(aligned, center, anchor,
                     t3d.axangles.axangle2mat([0, 1, 0], -np.pi / 2))]
        for i, target in enumerate(goals):
            if i >= 3:
                break
            if self._plan_chain([('upright', target, None)], log, paths[-1][2]['position'][-1]):
                return 3
        return 2

    def _select_flat_arm(self, box, axis, diag):
        args = {k: spec[0] for k, spec in NUMERIC['grasp'].items()}
        options = []
        diag['candidates'] = {}
        for side, group, ids in [('left', 'side', [0, 1, 2, 3]), ('right', 'end', [4, 5, 6, 7])]:
            with self._using_arm(side):
                self.drop_arm = side
                point = np.asarray(self.task.box.get_contact_point(ids[0], 'list')[:3])
                tcp = np.asarray(getattr(self.task.robot, 'get_' + side + '_tcp_pose')()[:3])
                distance = float(np.linalg.norm(point - tcp))
                preferred = (box.p[0] >= 0) == (side == 'right')
                log = self.grasp_search_diagnostics = dict(distance_m=distance, selected_contact_group=group)
                diag['candidates'][side] = log
                try:
                    _, moves = self._search_downward_grasp(ids, args['pre_grasp_distance_m'],
                                                           args['grasp_distance_m'])
                except PlanningFailure:
                    rank, reservation = -1, None
                else:
                    rank = self._preview_followup(moves[-2].target_pose, box, axis, log)
                    reservation = (side, group, args, log.copy(), self._grasp_paths)
                log['followup_rank'] = rank
                # Prefer the near workspace for comparable endpoint distances.
                options.append(((rank, .15 * preferred - distance), side, reservation))
        _, self.drop_arm, self._reserved_grasp = max(options, key=lambda item: item[0])
        self.drop_pull = self._reserved_grasp is None
        if self.drop_pull:
            # Still at home with both fingers clear. No exchange after partial motion.
            for _, side, _ in sorted(options, reverse=True):
                with self._using_arm(side):
                    self.drop_arm = side
                    try:
                        self._small_end_grasp(.07, .7, 0., preview=True)
                    except NoSmallEndPath:
                        diag['candidates'][side]['small_end'] = 'unreachable'
                        continue
                    diag['candidates'][side]['small_end'] = 'reachable'
                    break
            else:
                # Preserve the left-only hook fallback through the original compound.
                self.drop_arm = 'left'
                if not self.hook_available():
                    diag['route'] = 'unreachable'
                    raise PlanningFailure('neither arm has a safe tabletop approach')
        diag.update(route=self.drop_arm + ('_pull' if self.drop_pull else '_horizontal'))

    def _recover_dropped(self, allow_direct=True):
        self._reserved_grasp = None
        self.drop_arm = 'left' if allow_direct else None
        self.right_independent = self.drop_pull = False
        self.direct_right = False
        self.receiver_angle = 0.
        self.horizontal_left_grasp = False
        self.failed_receiver_angles.clear()
        self.vertical_only = False
        diag = self.drop_diagnostics = dict(route='restart_grasp')
        self._wait_for_table()
        self._home_after_drop((self.arm.opposite, self.arm))
        if not allow_direct or str(self.arm) != 'left':
            return
        task, right = self.task, self.arm.opposite
        rotation = t3d.quaternions.quat2mat(task.box.get_pose().q)
        if abs(rotation[2, 2]) < .45:
            self._select_flat_arm(task.box.get_pose(), rotation[:, 2], diag)
            return
        # Signed axis: functional point 0 must be down, not merely vertical.
        if not rotation[2, 2] >= np.cos(np.deg2rad(10)):
            diag['fallback'] = 'wrong_end_or_tilt'
            return
        center = np.asarray(task.box.get_contact_point(4, 'list')[:3])
        plan = self.handover_transfer_diagnostics = dict(direct_drop=True, receiving_contacts=[4,5,6,7])
        diag['receiver'] = plan
        paths = self._plan_receiver(right, center, rotation, plan, 0.)
        if paths is None:
            diag['fallback'] = 'unreachable'
            return
        try:
            self._check_receiver_gap(paths[0], paths[1], 'receiver_gap_m')
        except PlanningFailure:
            diag['fallback'] = 'arm_clearance'
            return
        self._execute_receiver_paths(*paths)
        self._move(task.close_gripper(right))
        # Recheck the actual grasp, including the signed end after any motion.
        pose = task.box.get_pose()
        axis = t3d.quaternions.quat2mat(pose.q)[:, 2]
        offset = float(np.dot(np.asarray(task.robot.get_right_tcp_pose()[:3])-pose.p, axis))
        bilateral = self.check_grasp(right)
        diag.update(grip_axis_offset_m=offset, contact_check=self.grasp_check_diagnostics)
        if (bilateral and -.10 <= offset <= -.04 and axis[2] >= np.cos(np.deg2rad(10))
                and task.robot.get_right_tcp_pose()[2] < pose.p[2]):
            self.direct_right = True
            self.drop_arm = 'right'
            diag['route'] = 'right_to_place'
            return
        if not self._table_support():
            raise PlanningFailure('unverified receiver grasp without table support')
        diag['fallback'] = 'grasp_not_verified'
        self._home_after_drop((right,))

    def receive_handover(self):
        """Stop with both grippers commanded closed for visual inspection."""
        task, arm = self.task, self.arm
        self.handover_transfer_diagnostics = {}
        if not self.handover_ready:
            raise RuntimeError('handover adjustment has not passed verticality check')
        self.handover_ready = False
        box = task.box.get_pose()
        block_rotation = t3d.quaternions.quat2mat(box.q)
        current_axis = block_rotation[:, 2]
        current_angle = float(np.degrees(np.arccos(np.clip(abs(current_axis[2]), 0, 1))))
        self.handover_transfer_diagnostics = {'axis_before_transfer': current_axis.tolist(),
                                               'vertical_angle_deg': current_angle}
        if current_angle > 10.0:
            raise RuntimeError('handover verticality no longer meets tolerance')
        contacts = [4, 5, 6, 7]
        if str(arm) == 'left':
            sign = self._upper_grip(box, current_axis, self.handover_transfer_diagnostics)
            if sign < 0:
                contacts = [0, 1, 2, 3]
        self.handover_transfer_diagnostics['receiving_contacts'] = contacts
        from collision import set_block_obstacle
        other = arm.opposite
        if str(other) == 'right':
            self._right_face_grasp(other, contacts, block_rotation)
        else:
            grasp = task.grasp_actor(task.box, arm_tag=other, pre_grasp_dis=0.10,
                                     grasp_dis=0.0, contact_point_id=contacts)
            set_block_obstacle(task, other, True)
            try:
                self._move((grasp[0], [grasp[1][0]]))
            finally:
                set_block_obstacle(task, other, False)
            self._move((grasp[0], grasp[1][1:]))
        diag = self.handover_transfer_diagnostics
        if 'jaw_axis_local' in diag:
            normal = t3d.quaternions.quat2mat(task.box.get_pose().q)[:, diag['jaw_axis_local']]
            actual_jaw = t3d.quaternions.quat2mat(task.robot.get_right_tcp_pose()[3:])[:, 1]
            diag['jaw_face_error_after_close_deg'] = float(
                np.degrees(np.arccos(np.clip(abs(actual_jaw @ normal), 0, 1))))
        diag['phase'] = 'receiver_closed'

    def _open_and_retreat(self, arm, giving=False):
        from collision import set_block_obstacle
        task = self.task
        self._move(task.open_gripper(arm))
        if giving:
            self.handover_transfer_diagnostics['phase'] = 'giver_retreat'
        set_block_obstacle(task, arm, True)
        try:
            if giving and str(arm) == 'left':
                log = self.handover_transfer_diagnostics['giver_paths'] = []
                self._checked_left_retreat((.10, .075, .05), log)
            else:
                self._move(task.move_by_displacement(arm, z=0.1, move_axis='arm'))
        finally:
            set_block_obstacle(task, arm, False)

    def _checked_left_retreat(self, distances, attempts):
        for distance in distances:
            log = dict(distance_m=distance, capture_joint_positions=True)
            attempts.append(log)
            _, moves = self.task.move_by_displacement(self.arm, z=distance, move_axis='arm')
            paths = self._plan_chain([('retreat', moves[0].target_pose,
                                       moves[0].args.get('constraint_pose'))], log)
            if not paths:
                continue
            path = paths[0][2]
            if not left_wrist_safe(self.task.robot.left_arm_joints_name, path['position'], log):
                continue
            if not self._clear_path('left', path, log, 'retreat_checked'):
                log['rejected'] = 'arm_collision'
                continue
            log['selected'] = True
            self._run_chain(paths, log, settle=50)
            return
        raise PlanningFailure('no collision-free giver retreat within wrist limit')

    def recover_giver_retreat(self):
        """Replan left-arm clearance after an interrupted giver retreat."""
        from collision import set_block_obstacle
        diag = self.handover_transfer_diagnostics
        if diag.get('phase') != 'giver_retreat' or str(self.arm) != 'left':
            raise PlanningFailure('giver retreat recovery requires interrupted handover')
        recovery = diag['retreat_recovery'] = {'capture_joint_positions': True}
        recovery['start_contacts'] = [dict(bodies=[b.entity.name for b in c.bodies], impulses=[list(map(float, p.impulse)) for p in c.points]) for c in self.task.scene.get_contacts()]
        set_block_obstacle(self.task, self.arm, True)
        try:
            with self._using_arm('left'):
                recovery['attempts'] = []
                self._checked_left_retreat((.05,), recovery['attempts'])
        finally:
            set_block_obstacle(self.task, self.arm, False)
        diag['phase'] = 'complete'

    def withdraw_receiver(self):
        diag = self.handover_transfer_diagnostics
        if diag['phase'] != 'receiver_closed':
            raise RuntimeError('cannot withdraw after release has started')
        diag['phase'] = 'withdrawing_receiver'
        self._open_and_retreat(self.arm.opposite)
        diag['phase'] = 'receiver_withdrawn'

    def partial_release(self):
        diag = self.handover_transfer_diagnostics
        if diag['phase'] != 'receiver_closed':
            raise RuntimeError('receiver has not closed')
        diag['phase'] = 'partial_release'
        self._move(self.task.open_gripper(self.arm, pos=0.5))
        diag['phase'] = 'partially_open'

    def finish_handover(self):
        diag = self.handover_transfer_diagnostics
        if diag['phase'] not in ('receiver_closed', 'partially_open'):
            raise RuntimeError('handover release is not ready')
        diag['phase'] = 'release'
        self._open_and_retreat(self.arm, giving=True)
        diag['phase'] = 'complete'

    def execute(self, action):
        action = validate_actions([action])[0]
        name = action['skill']
        side = action.get('arm', str(self.arm))
        if name in ('right_upright', 'prepare_right_regrasp'):
            side = 'right'
        if name not in ('recover_dropped', 'grasp'):
            self._reserved_grasp = None
        if name == 'single_finger_hook' and side != 'left':
            raise ValueError('hook is left only')
        with self._using_arm(side):
            self._execute(action)

    def _execute(self, action):
        name = action['skill']
        if name in COMPOUND_RECOVERIES or name == 'recover_slipping':
            raise ValueError('compound recovery requires the multi-frame controller')
        if name not in ('wait', 'check_grasp', 'handover_transfer'):
            self.handover_ready = False
        args = {key: action.get(key, spec[0]) for key, spec in NUMERIC[name].items()}
        task, arm = self.task, self.arm
        if str(arm) == 'right' and name in ('open_gripper', 'retreat_gripper', 'small_end_grasp'):
            if self._finger_contact(arm) and not self._table_support():
                raise PlanningFailure('refusing unsupported right release')
            self.direct_right = False
        if name == 'grasp':
            self.direct_right = False
        if name == 'recover_dropped':
            self._drop_waits = []
            try:
                self._recover_dropped()
            finally:
                self.drop_diagnostics['table_waits'] = self._drop_waits
                self._drop_waits = None
        elif name == 'prepare_right_regrasp':
            self._prepare_right_regrasp()
        elif name == 'right_upright':
            self._right_upright()
        elif name == 'grasp':
            self.right_independent = str(arm) == 'right'
            self.failed_receiver_angles.clear()
            self.vertical_only = False
            self.grasp_search_diagnostics = {'result': 'original_candidate'}
            box = task.box.get_pose()
            rotation = t3d.quaternions.quat2mat(box.q)
            half_sizes = np.asarray(task.box.config['scale'])
            bottom = float(box.p[2] - np.dot(np.abs(rotation[2, :]), half_sizes))
            table_height = float(task.table.get_pose().p[2])
            horizontal_on_table = abs(rotation[2, 2]) < 0.45 and abs(bottom - table_height) < 0.015
            self.horizontal_left_grasp = False
            left_flat = horizontal_on_table and str(arm) == 'left'
            if self.right_independent and (self._finger_contact(arm.opposite) or self._finger_contact(arm)):
                raise RightGripFailure('finger contact before grasp; use supported regrasp')
            if self.right_independent and not horizontal_on_table:
                raise PlanningFailure('right top grasp requires horizontal tabletop block')
            mode = 'end' if self.right_independent else action.get('contact', 'side')
            groups = {'side': [0, 1, 2, 3], 'end': [4, 5, 6, 7]}
            order = [mode]
            if mode == 'nearest':
                tcp = np.asarray(getattr(task.robot, f'get_{arm}_tcp_pose')()[:3])
                distances = {key: float(np.linalg.norm(np.asarray(
                    task.box.get_contact_point(ids[0], 'list')[:3]) - tcp))
                    for key, ids in groups.items()}
                order = sorted(groups, key=distances.get)
                if not left_flat:
                    order = order[:1]
                self.grasp_search_diagnostics.update(requested_contact=mode, gripper_to_contact_m=distances)
            self.grasp_search_diagnostics['attempted_groups'] = []
            self._grasp_paths = None
            reserved, self._reserved_grasp = self._reserved_grasp, None
            if (reserved and reserved[0] == str(arm) and horizontal_on_table
                    and reserved[1] == mode and args == reserved[2]):
                self.grasp_search_diagnostics = reserved[3]
                self._run_chain(reserved[4], self.grasp_search_diagnostics)
                self._move(task.close_gripper(arm))
                self.horizontal_left_grasp = left_flat
                if self.right_independent:
                    self._right_grip()
                return
            for group in order:
                self.grasp_search_diagnostics['attempted_groups'].append(group)
                try:
                    grasp = self._plan_grasp_group(groups[group], args, horizontal_on_table,
                                                   preflight=bool(self.drop_arm or self.right_independent or left_flat and mode == 'nearest'))
                except PlanningFailure:
                    if group == order[-1]:
                        raise
                    continue
                # Only retry before motion, never after partial execution.
                self.grasp_search_diagnostics['selected_contact_group'] = group
                if self.offset_case:
                    moves = [item for item in grasp[1] if item.action == 'move']
                    self._grasp_paths, _ = self._offset_paths(
                        [m.target_pose for m in moves], [m.args.get('constraint_pose') for m in moves],
                        self.grasp_search_diagnostics)
                if self._grasp_paths:
                    self._run_chain(self._grasp_paths, self.grasp_search_diagnostics)
                    self._move((arm, [a for a in grasp[1] if a.action != 'move']))
                else:
                    self._move(grasp)
                self.horizontal_left_grasp = left_flat
                if self.right_independent:
                    self._right_grip()
                break
        elif name == 'check_grasp':
            if not self.check_grasp():
                raise RuntimeError('bilateral contact not confirmed')
        elif name == 'single_finger_hook':
            self._single_finger_hook(**args)
        elif name == 'small_end_grasp':
            self._small_end_grasp(**args)
        elif name == 'align_held_x':
            box = task.box.get_pose()
            axis = t3d.quaternions.quat2mat(box.q)[:, 2]
            axis_yaw = np.arctan2(axis[1], axis[0])
            ee = np.asarray(task.get_arm_pose(arm), dtype=float)
            self.x_alignment_diagnostics = {'box_before': np.asarray(box.p).tolist(),
                                            'axis_before': axis.tolist(),
                                            'target_angle_limit_deg': 30.0,
                                            'center_offset_limit_m': 0.04,
                                            'candidates': []}
            try:
                left = str(arm) == 'left'
                if left:
                    grip = self._left_grip_projection(box, axis)
                    self.x_alignment_diagnostics['grip_axis_offset_m'] = grip
                    if not abs(grip) > 1e-6:
                        raise PlanningFailure('cannot distinguish held end for x-alignment')
                else:
                    grip = self._right_grip()
                    self.x_alignment_diagnostics['grip_axis_offset_m'] = grip
                if abs(axis[0]) >= np.cos(np.deg2rad(30)) and grip * axis[0] > 1e-6:
                    self.x_alignment_diagnostics.update(skipped=True, selected_yaw_deg=0.)
                    return
                yaws = []
                for target_angle in (0, -15, 15, -25, 25):
                    yaw = (np.deg2rad(target_angle) - axis_yaw + np.pi / 2) % np.pi - np.pi / 2
                    yaws.extend((yaw, yaw - np.copysign(np.pi, yaw if yaw else 1.0)))
                yaws.sort(key=abs)
                offsets = [np.zeros(3)]
                offsets += [np.array([radius * np.cos(angle), radius * np.sin(angle), 0.0])
                            for radius in (0.02, 0.04)
                            for angle in np.arange(8) * np.pi / 4]
                selected = None
                for yaw in yaws:
                    rotation = t3d.axangles.axangle2mat([0, 0, 1], yaw)
                    target_axis = rotation @ axis
                    angle = np.degrees(np.arccos(np.clip(abs(target_axis[0]), 0, 1)))
                    if angle > 30.0 or grip * target_axis[0] <= 0:
                        continue
                    target_position = np.asarray(box.p) + rotation @ (ee[:3] - np.asarray(box.p))
                    target_quat = t3d.quaternions.mat2quat(
                        rotation @ t3d.quaternions.quat2mat(ee[3:])).tolist()
                    for offset in offsets:
                        target = (target_position + offset).tolist() + target_quat
                        row = dict(yaw_deg=float(np.degrees(yaw)), target_axis_x_angle_deg=float(angle),
                                   center_offset_m=offset.tolist())
                        self.x_alignment_diagnostics['candidates'].append(row)
                        paths = self._plan_chain([('status', target, None)], row)
                        if paths:
                            selected = (target, yaw, offset, paths)
                            break
                    if selected is not None:
                        break
                if selected is None:
                    raise PlanningFailure('no feasible x-alignment target satisfying orientation and center offset constraints')
                target, yaw, offset, paths = selected
                self.x_alignment_diagnostics.update(target_ee_pose=target,
                    selected_yaw_deg=float(np.degrees(yaw)), selected_center_offset_m=offset.tolist())
                self._run_chain(paths, self.x_alignment_diagnostics)
            finally:
                box = task.box.get_pose()
                self.x_alignment_diagnostics['box_after'] = np.asarray(box.p).tolist()
                self.x_alignment_diagnostics['axis_after'] = t3d.quaternions.quat2mat(box.q)[:, 2].tolist()
            if not left:
                after = np.asarray(self.x_alignment_diagnostics['axis_after'])
                if not (after[0] <= -np.cos(np.deg2rad(30)) and self._right_grip() * after[0] > 0):
                    raise PlanningFailure('right horizontal orientation not verified')
            if left:
                after = np.asarray(self.x_alignment_diagnostics['axis_after'])
                actual = self._left_grip_projection(box, after)
                self.x_alignment_diagnostics.update(grip_x_after_m=float(actual * after[0]),
                    held_end_x_after_m=float(grip * after[0]))
                if not (grip * after[0] > 0 and actual * after[0] > 1e-6
                        and abs(after[0]) >= np.cos(np.deg2rad(30))):
                    raise RuntimeError('x-alignment did not verify right-side grip within angle tolerance')
        elif name == 'lift':
            if str(arm) == 'right':
                self._right_grip()
            self._move(task.move_by_displacement(arm, z=args['distance_m']))
        elif name == 'move_by':
            self._move(task.move_by_displacement(arm, x=args['x_m'], y=args['y_m'], z=args['z_m']))
        elif name == 'pull_toward_camera':
            if str(arm) == 'right' and (not self._table_support() or not self.check_grasp()):
                raise PlanningFailure('right pull requires supported bilateral grasp')
            camera = np.asarray(task.cameras.static_camera_info_list[task.cameras.head_camera_id]['position'])
            direction = camera[:2] - np.asarray(task.box.get_pose().p[:2])
            if np.linalg.norm(direction) < 1e-6:
                raise PlanningFailure('camera direction undefined')
            direction /= np.linalg.norm(direction)
            delta = args['distance_m'] * direction
            self._move(task.move_by_displacement(arm, x=float(delta[0]), y=float(delta[1])))
        elif name == 'open_gripper':
            self._move(task.open_gripper(arm, pos=args['position']))
        elif name == 'close_gripper':
            self._move(task.close_gripper(arm, pos=args['position']))
        elif name == 'retreat_gripper':
            from collision import set_block_obstacle
            self.retreat_diagnostics = {'box_before_release': task.box.get_pose().p.tolist()}
            self._move(task.open_gripper(arm))
            self.retreat_diagnostics['box_after_release'] = task.box.get_pose().p.tolist()
            pose = np.asarray(task.get_arm_pose(arm), dtype=float)
            away = -t3d.quaternions.quat2mat(pose[3:])[:, 0]
            away[2] = 0.0
            if np.linalg.norm(away) < 1e-6:
                away = pose[:3] - np.asarray(task.box.get_pose().p)
                away[2] = 0.0
            if np.linalg.norm(away) < 1e-6:
                away = np.array([1. if str(arm) == 'right' else -1., 0., 0.])
            away /= np.linalg.norm(away)
            delta = args['distance_m'] * away + np.array([0.0, 0.0, args['lift_m']])
            self.retreat_diagnostics['displacement_m'] = delta.tolist()
            self.retreat_diagnostics['box_before_motion'] = task.box.get_pose().p.tolist()
            set_block_obstacle(task, arm, True)
            try:
                self._move(task.move_by_displacement(arm, x=delta[0], y=delta[1], z=delta[2]))
            finally:
                self.retreat_diagnostics['box_after_motion'] = task.box.get_pose().p.tolist()
                set_block_obstacle(task, arm, False)
            if str(arm) == 'right' or self.drop_arm:
                self._wait_for_table()
        elif name == 'return_to_start':
            if str(arm) == 'right':
                if self._finger_contact(arm):
                    raise PlanningFailure('release and retreat before returning right arm')
                from collision import set_block_obstacle
                set_block_obstacle(task, arm, True)
                try:
                    self._move(task.back_to_origin(arm))
                finally:
                    set_block_obstacle(task, arm, False)
            else:
                self._move(task.back_to_origin(arm))
        elif name == 'wait':
            for _ in range(args['steps']):
                task.scene.step()
        elif name == 'handover_adjust':
            self.handover_adjust_diagnostics = {}
            if self.horizontal_left_grasp:
                box = task.box.get_pose()
                axis = t3d.quaternions.quat2mat(box.q)[:, 2]
                if not self._left_grip_projection(box, axis) * axis[0] > 1e-6:
                    raise RuntimeError('right-side grip required before adjustment; use align_held_x')
                if abs(axis[0]) < np.cos(np.deg2rad(30)):
                    raise RuntimeError('X angle above 30 degrees; use align_held_x')
            try:
                self._handover_adjust(**args)
            finally:
                self.vertical_only = False
            # The initial horizontal alignment prerequisite is now consumed.
            self.horizontal_left_grasp = False
        elif name == 'recover_giver_retreat':
            self.recover_giver_retreat()
        elif name == 'handover_transfer':
            self.receive_handover()
            self.finish_handover()
        elif name == 'handover':
            self.execute({'skill': 'handover_adjust'})
            self.execute({'skill': 'handover_transfer'})
        elif name == 'place':
            if self.right_independent or self.direct_right:
                if not self.direct_right:
                    raise PlanningFailure('right_upright required before place')
                self._right_grip(upright=True)
            self._place(args['yaw_offset_deg'])

    @staticmethod
    def _place_goals(moves, pivot, yaw_deg):
        rotation = t3d.axangles.axangle2mat([0, 0, 1], np.deg2rad(yaw_deg))
        goals = []
        for move in moves:
            if move.action == 'move':
                pose = np.asarray(move.target_pose, dtype=float)
                position = pivot + rotation @ (pose[:3] - pivot)
                orientation = rotation @ t3d.quaternions.quat2mat(pose[3:])
                goals.append(position.tolist() + t3d.quaternions.mat2quat(orientation).tolist())
        return goals

    def _place(self, yaw_deg):
        task, arm = self.task, self.arm
        diag = self.place_diagnostics = dict(attempts=[], phase='plan')
        target = task.target_box.get_functional_point(1, 'pose')
        pivot = np.asarray(target.p, dtype=float)
        _, moves = task.place_actor(task.box, target_pose=target, arm_tag=arm.opposite,
            functional_point_id=0, pre_dis=.05, dis=0., constrain='align', pre_dis_axis='fp')
        robot = task.robot
        entity = robot.right_entity
        names = [j.get_name() for j in entity.get_active_joints()]
        indices = [names.index(n) for n in robot.right_arm_joints_name]
        wrist = names.index('fr_joint5') if 'fr_joint5' in robot.right_arm_joints_name else None
        start = np.asarray(entity.get_qpos()).copy()
        yaws = [yaw_deg] if yaw_deg is not None else range(-135, 181, 45)
        best = None
        for yaw in yaws:
            attempt = dict(yaw_deg=yaw)
            diag['attempts'].append(attempt)
            pre_goal, down_goal = self._place_goals(moves, pivot, yaw)
            q = start.copy()
            pre = robot.right_plan_path(pre_goal, last_qpos=q)
            if not self._check_arm_path(pre, start[indices], attempt, 'pre'):
                continue
            q[indices] = pre['position'][-1]
            down = robot.right_plan_path(down_goal, last_qpos=q)
            if not self._check_arm_path(down, q[indices], attempt, 'down'):
                continue
            if self.direct_right and not all(self._clear_path('right', path, attempt, key)
                                             for key, path in [('pre', pre), ('down', down)]):
                continue
            travel = np.add(attempt['pre_travel_deg'], attempt['down_travel_deg'])
            bend = 0.
            if wrist is not None:
                column = indices.index(wrist)
                bend = max(float(np.rad2deg(np.abs(path['position'][:, column]).max()))
                           for path in (pre, down))
            cost = float(travel.sum()) + bend
            attempt.update(peak_wrist_bend_deg=bend, score_deg=cost)
            if best is None or cost < best[0]:
                best = cost, yaw, pre, down
        if best is None:
            raise PlanningFailure('no feasible pre-place and descent pair')
        _, yaw, pre, down = best
        diag['selected_yaw_deg'] = yaw
        # Keep the original simultaneous left return, with no right-arm replanning.
        diag['phase'] = 'plan_return'
        left = None
        if not self.direct_right:
            left = task.left_move_to_pose(pose=task.back_to_origin(arm)[1][0].target_pose)
            if not task.plan_success or left is None or left.get('status') != 'Success':
                raise PlanningFailure('left return planning failed')
        for phase, path, other in [('pre', pre, left), ('down', down, None)]:
            diag['phase'] = phase
            task.right_joint_path.append(path)
            controls = dict(left_arm=other, right_arm=path, left_gripper=None, right_gripper=None)
            if task.take_dense_action(controls) is not True:
                raise RuntimeError('place trajectory execution failed: ' + phase)
            actual = np.asarray(entity.get_qpos())[indices]
            error = np.degrees(np.abs(actual - path['position'][-1]))
            diag[phase + '_error_deg'] = error.tolist()
            if not np.isfinite(error).all() or error.max() > 2.:
                raise RuntimeError('place trajectory tracking error: ' + phase)
        diag['phase'] = 'release'
        self._move(task.open_gripper(arm.opposite))
        diag['phase'] = 'completed'
