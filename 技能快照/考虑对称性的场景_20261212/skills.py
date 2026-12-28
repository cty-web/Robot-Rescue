"""Parameterized handover-block skills built on RoboTwin's native actions."""

import numpy as np
import transforms3d as t3d

from envs.utils import Action

# Each value is (default, minimum, maximum); enum and target are handled below.
NUMERIC = {
    'grasp': {'pre_grasp_distance_m': (0.07, 0.02, 0.15),
              'grasp_distance_m': (0.0, 0.0, 0.05)},
    'small_end_grasp': {'pre_grasp_distance_m': (0.07, 0.02, 0.15),
                        'end_offset_fraction': (0.7, 0.5, 0.9),
                        'approach_angle_deg': (0.0, 0.0, 90.0)},
    'align_held_x': {},
    'lift': {'distance_m': (0.1, 0.02, 0.2)},
    'move_by': {'x_m': (0.0, -0.2, 0.2), 'y_m': (0.0, -0.2, 0.2),
                'z_m': (0.0, -0.2, 0.2)},
    'open_gripper': {'position': (1.0, 0.0, 1.0)},
    'close_gripper': {'position': (0.0, 0.0, 1.0)},
    'retreat_gripper': {'distance_m': (0.10, 0.02, 0.20),
                        'lift_m': (0.10, 0.02, 0.20)},
    'pull_toward_camera': {'distance_m': (0.10, 0.01, 0.20)},
    'wait': {'steps': (125, 1, 1000)},
    'return_to_start': {}, 'handover': {}, 'handover_adjust': {}, 'handover_transfer': {},
    'place': {'yaw_offset_deg': (0.0, -180.0, 180.0)},
}
TARGETED = {'grasp', 'small_end_grasp', 'align_held_x', 'lift', 'pull_toward_camera', 'retreat_gripper'}


class PlanningFailure(RuntimeError):
    """The motion planner did not find a path for the current request."""


def validate_actions(actions):
    """Validate the whole model-proposed sequence before any action begins."""
    if not isinstance(actions, list) or len(actions) > 8:
        raise ValueError('actions must be a list of at most 8 skills')
    validated = []
    for action in actions:
        if not isinstance(action, dict) or action.get('skill') not in NUMERIC:
            raise ValueError('unknown or invalid skill')
        name = action['skill']
        allowed = {'skill', *NUMERIC[name]}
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
        self.handover_ready = False
        self.horizontal_left_grasp = False

    def _move(self, *actions):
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

    def _handover_adjust(self):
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
        travel_limit_deg = 180.0
        self.handover_adjust_diagnostics = {
            'held_end_sign': held_sign, 'lower_functional_point': lower_point,
            'attempts': [], 'settle_steps': 125, 'joint_travel_limit_deg': travel_limit_deg}
        for tilt, direction in candidates:
            axis = [np.cos(direction), np.sin(direction), 0.0]
            rotation = t3d.axangles.axangle2mat(axis, np.deg2rad(tilt)) @ base_rotation
            target = base[:3].tolist() + t3d.quaternions.mat2quat(rotation).tolist()
            # Both place_actor distances were zero. Compute the common pose once.
            pose = task.get_place_pose(task.box, target_pose=target, arm_tag=arm,
                                       functional_point_id=lower_point, pre_dis=0, constrain='free')
            path = plan(pose, last_qpos=initial_qpos.copy())
            attempt = {'target_tilt_deg': tilt, 'tilt_axis_world': axis,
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
            break
        else:
            raise PlanningFailure('no feasible handover adjustment within tilt and joint travel limits')

        self.handover_adjust_diagnostics.update(selected_target_tilt_deg=tilt,
            selected_tilt_axis_world=axis, trajectory_steps=len(positions))
        # task.move would replan. Feed the checked trajectory to its native execution step.
        controls = dict(left_arm=None, right_arm=None, left_gripper=None, right_gripper=None)
        controls[f'{side}_arm'] = path
        getattr(task, f'{side}_joint_path').append(path)
        if task.take_dense_action(controls) is not True:
            raise RuntimeError('handover adjustment trajectory execution failed')
        for _ in range(125):
            task.scene.step()
        box = task.box.get_pose()
        block_axis = t3d.quaternions.quat2mat(box.q)[:, 2]
        vertical_angle = float(np.degrees(np.arccos(np.clip(abs(block_axis[2]), 0, 1))))
        self.handover_adjust_diagnostics.update(box_after=np.asarray(box.p).tolist(),
            axis_after=block_axis.tolist(), vertical_angle_deg=vertical_angle)
        if vertical_angle > 10.0:
            raise RuntimeError('handover adjustment did not meet verticality tolerance')
        if side == 'left':
            if self._upper_grip(box, block_axis, self.handover_adjust_diagnostics) != held_sign:
                raise RuntimeError('held end changed during adjustment')
        self.handover_ready = True

    def _small_end_grasp(self, pre_grasp_distance_m, end_offset_fraction, approach_angle_deg):
        task, arm = self.task, self.arm
        self.small_end_alignment = []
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
        robot = task.robot
        side = str(arm)
        entity = getattr(robot, f'{side}_entity')
        plan = getattr(robot, f'{side}_plan_path')
        joint_names = [joint.get_name() for joint in entity.get_active_joints()]
        indices = [joint_names.index(name) for name in getattr(robot, f'{side}_arm_joints_name')]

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
                qpos = np.asarray(entity.get_qpos()).copy()
                path = plan(pre, last_qpos=qpos)
                if path.get('status') != 'Success':
                    continue
                qpos[indices] = path['position'][-1]
                if plan(grasp, last_qpos=qpos).get('status') != 'Success':
                    continue
                self.small_end_alignment.append({'stage': 'target', 'approach_angle_deg': approach_angle_deg,
                                                 'target_tcp': contact.tolist(), 'target_ee': grasp})
                self._move((arm, [Action(arm, 'move', target_pose=pre),
                                  Action(arm, 'move', target_pose=grasp)]))
                for _ in range(125):
                    task.scene.step()
                tcp = getattr(robot, f'get_{side}_tcp_pose')()
                end = (np.asarray(task.box.get_pose().p) + sign * half_length
                       * t3d.quaternions.quat2mat(task.box.get_pose().q)[:, 2])
                self.small_end_alignment.append({'stage': 'after_approach_settled',
                                                 'target_tcp_height_m': float(contact[2]),
                                                 'actual_tcp_pose': tcp,
                                                 'actual_minus_target_height_m': float(tcp[2] - contact[2]),
                                                 'current_end_center': end.tolist()})
                self._move(task.close_gripper(arm))
                return
        raise PlanningFailure('no feasible small-end grasp approach')

    def _search_downward_grasp(self, contact_ids, pre_distance, grasp_distance):
        task, arm, robot = self.task, self.arm, self.task.robot
        side = str(arm)
        entity = getattr(robot, f'{side}_entity')
        plan = getattr(robot, f'{side}_plan_path')
        names = [joint.get_name() for joint in entity.get_active_joints()]
        indices = [names.index(name) for name in getattr(robot, f'{side}_arm_joints_name')]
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
            qpos = np.asarray(entity.get_qpos()).copy()
            pre_plan = plan(pre, last_qpos=qpos)
            if pre_plan.get('status') != 'Success':
                continue
            qpos[indices] = pre_plan['position'][-1]
            goal = (np.asarray(pre[:3]) + (pre_distance - grasp_distance) * direction).tolist() + pre[3:]
            if plan(goal, last_qpos=qpos, constraint_pose=[1, 1, 1, 0, 0, 0]).get('status') != 'Success':
                continue
            self.grasp_search_diagnostics.update(result='found', contact_id=contact_id)
            return (arm, [Action(arm, 'move', target_pose=pre),
                          Action(arm, 'move', target_pose=goal, constraint_pose=[1, 1, 1, 0, 0, 0]),
                          Action(arm, 'close')])
        self.grasp_search_diagnostics['result'] = 'no_feasible_downward_candidate'
        raise PlanningFailure('no feasible downward grasp candidate for horizontal block')

    def _grasp_path_available(self, moves):
        robot = self.task.robot
        joints = robot.left_entity.get_active_joints()
        names = [joint.get_name() for joint in joints]
        indices = [names.index(name) for name in robot.left_arm_joints_name]
        qpos = np.asarray(robot.left_entity.get_qpos()).copy()
        for move in moves:
            path = robot.left_plan_path(move.target_pose, last_qpos=qpos,
                                        constraint_pose=move.args.get("constraint_pose"))
            if path.get('status') != 'Success':
                return False
            qpos[indices] = path['position'][-1]
        return True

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
    def _face_approaches(block_rotation):
        """Rank inward side normals by angular distance to horizontal world -X."""
        candidates = [(i, sign * block_rotation[:, i]) for i in (0, 1) for sign in (-1, 1)]
        return sorted(candidates, key=lambda item: (item[1][0], abs(item[1][2])))

    def _right_face_grasp(self, other, contacts, block_rotation):
        """Approach normal to a side, closing across the adjacent pair of faces."""
        from collision import set_block_obstacle
        task, robot = self.task, self.task.robot
        center = np.asarray(task.box.get_contact_point(contacts[0], 'list')[:3], dtype=float)
        entity = robot.right_entity
        names = [joint.get_name() for joint in entity.get_active_joints()]
        indices = [names.index(name) for name in robot.right_arm_joints_name]
        attempts = []
        diag = self.handover_transfer_diagnostics
        diag.update(face_attempts=attempts, receiving_point=center.tolist(),
                    block_rotation_before=block_rotation.tolist())
        constraint = [1, 1, 1, 0, 0, 0]
        for face, forward in self._face_approaches(block_rotation):
            # The tool's Y axis is the axis of the two prismatic finger joints.
            lateral = np.cross(forward, block_rotation[:, 2])
            for sign in (1, -1):
                jaw = sign * lateral
                rotation = np.column_stack((forward, jaw, np.cross(forward, jaw)))
                quat = t3d.quaternions.mat2quat(rotation).tolist()
                goal = (center - .12 * forward).tolist() + quat
                pre = (center - .22 * forward).tolist() + quat
                qpos = np.asarray(entity.get_qpos()).copy()
                set_block_obstacle(task, other, True)
                try:
                    path = robot.right_plan_path(pre, last_qpos=qpos)
                finally:
                    set_block_obstacle(task, other, False)
                attempt = dict(direction_world=forward.tolist(), jaw_sign=sign,
                               jaw_axis_local=1 - face, pre=str(path.get('status')))
                attempts.append(attempt)
                if attempt['pre'] != 'Success':
                    continue
                qpos[indices] = path['position'][-1]
                approach = robot.right_plan_path(goal, last_qpos=qpos, constraint_pose=constraint)
                attempt['approach'] = str(approach.get('status'))
                if attempt['approach'] != 'Success':
                    continue
                diag.update(approach_mode='face_aligned', direction_world=forward.tolist(),
                            jaw_world=jaw.tolist(), jaw_axis_local=1 - face,
                            elevation_deg=float(np.degrees(np.arcsin(np.clip(forward[2], -1, 1)))))
                return other, [Action(other, 'move', target_pose=pre),
                               Action(other, 'move', target_pose=goal, constraint_pose=constraint),
                               Action(other, 'close')]
        raise PlanningFailure('no feasible face-aligned right grasp')

    def _left_grip_projection(self, box, axis):
        # Project the TCP onto the block's long axis, ignoring lateral jaw offset.
        tcp = np.asarray(self.task.robot.get_left_tcp_pose()[:3])
        return float(np.dot(tcp - box.p, axis))

    def execute(self, action):
        action = validate_actions([action])[0]
        name = action['skill']
        if name not in ('wait', 'handover_transfer'):
            self.handover_ready = False
        args = {key: action.get(key, spec[0]) for key, spec in NUMERIC[name].items()}
        task, arm = self.task, self.arm
        if name == 'grasp':
            self.grasp_search_diagnostics = {'result': 'original_candidate'}
            box = task.box.get_pose()
            rotation = t3d.quaternions.quat2mat(box.q)
            half_sizes = np.asarray(task.box.config['scale'])
            bottom = float(box.p[2] - np.dot(np.abs(rotation[2, :]), half_sizes))
            table_height = float(task.table.get_pose().p[2])
            horizontal_on_table = abs(rotation[2, 2]) < 0.45 and abs(bottom - table_height) < 0.015
            self.horizontal_left_grasp = False
            left_flat = horizontal_on_table and str(arm) == 'left'
            mode = action.get('contact', 'nearest' if left_flat else 'side')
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
            for group in order:
                self.grasp_search_diagnostics['attempted_groups'].append(group)
                try:
                    grasp = self._plan_grasp_group(groups[group], args, horizontal_on_table,
                                                   preflight=left_flat and mode == 'nearest')
                except PlanningFailure:
                    if group == order[-1]:
                        raise
                    continue
                # Only retry before motion, never after partial execution.
                self.grasp_search_diagnostics['selected_contact_group'] = group
                self._move(grasp)
                self.horizontal_left_grasp = left_flat
                break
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
                yaws = []
                for target_angle in (0, -15, 15, -25, 25):
                    yaw = (np.deg2rad(target_angle) - axis_yaw + np.pi / 2) % np.pi - np.pi / 2
                    yaws.extend((yaw, yaw - np.copysign(np.pi, yaw if yaw else 1.0)))
                yaws.sort(key=abs)
                offsets = [np.zeros(3)]
                offsets += [np.array([radius * np.cos(angle), radius * np.sin(angle), 0.0])
                            for radius in (0.02, 0.04)
                            for angle in np.arange(8) * np.pi / 4]
                robot = task.robot
                side = str(arm)
                entity = getattr(robot, f'{side}_entity')
                plan = getattr(robot, f'{side}_plan_path')
                qpos = np.asarray(entity.get_qpos()).copy()
                selected = None
                for yaw in yaws:
                    rotation = t3d.axangles.axangle2mat([0, 0, 1], yaw)
                    target_axis = rotation @ axis
                    angle = np.degrees(np.arccos(np.clip(abs(target_axis[0]), 0, 1)))
                    if angle > 30.0 or (left and grip * target_axis[0] <= 0):
                        continue
                    target_position = np.asarray(box.p) + rotation @ (ee[:3] - np.asarray(box.p))
                    target_quat = t3d.quaternions.mat2quat(
                        rotation @ t3d.quaternions.quat2mat(ee[3:])).tolist()
                    for offset in offsets:
                        target = (target_position + offset).tolist() + target_quat
                        result = plan(target, last_qpos=qpos.copy())
                        status = str(result.get('status'))
                        self.x_alignment_diagnostics['candidates'].append(
                            {'yaw_deg': float(np.degrees(yaw)), 'target_axis_x_angle_deg': float(angle),
                             'center_offset_m': offset.tolist(), 'status': status})
                        if status == 'Success':
                            selected = (target, yaw, offset)
                            break
                    if selected is not None:
                        break
                if selected is None:
                    raise PlanningFailure('no feasible x-alignment target satisfying orientation and center offset constraints')
                target, yaw, offset = selected
                self.x_alignment_diagnostics.update(target_ee_pose=target,
                    selected_yaw_deg=float(np.degrees(yaw)), selected_center_offset_m=offset.tolist())
                self._move((arm, [Action(arm, 'move', target_pose=target)]))
            finally:
                box = task.box.get_pose()
                self.x_alignment_diagnostics['box_after'] = np.asarray(box.p).tolist()
                self.x_alignment_diagnostics['axis_after'] = t3d.quaternions.quat2mat(box.q)[:, 2].tolist()
            if left:
                after = np.asarray(self.x_alignment_diagnostics['axis_after'])
                actual = self._left_grip_projection(box, after)
                self.x_alignment_diagnostics.update(grip_x_after_m=float(actual * after[0]),
                    held_end_x_after_m=float(grip * after[0]))
                if not (grip * after[0] > 0 and actual * after[0] > 1e-6
                        and abs(after[0]) >= np.cos(np.deg2rad(30))):
                    raise RuntimeError('x-alignment did not verify right-side grip within angle tolerance')
        elif name == 'lift':
            self._move(task.move_by_displacement(arm, z=args['distance_m']))
        elif name == 'move_by':
            self._move(task.move_by_displacement(arm, x=args['x_m'], y=args['y_m'], z=args['z_m']))
        elif name == 'pull_toward_camera':
            camera = np.asarray(task.cameras.static_camera_info_list[task.cameras.head_camera_id]['position'])
            direction = camera[:2] - np.asarray(task.box.get_pose().p[:2])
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
        elif name == 'return_to_start':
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
            self._handover_adjust()
        elif name == 'handover_transfer':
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
                grasp = self._right_face_grasp(other, contacts, block_rotation)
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
            self._move(task.open_gripper(arm))
            # Plan the releasing arm's retreat against the block's current
            # pose. Its starting fingers may still touch the block, in which
            # case planning may fail and must be reported rather than bypassed.
            set_block_obstacle(task, arm, True)
            try:
                self._move(task.move_by_displacement(arm, z=0.1, move_axis='arm'))
            finally:
                set_block_obstacle(task, arm, False)
        elif name == 'handover':
            from collision import set_block_obstacle
            other = arm.opposite
            self._move(task.place_actor(task.box, target_pose=task.block_middle_pose,
                arm_tag=arm, functional_point_id=0, pre_dis=0, dis=0,
                is_open=False, constrain='free'))
            grasp = task.grasp_actor(task.box, arm_tag=other, pre_grasp_dis=0.10,
                grasp_dis=0.0, contact_point_id=[4, 5, 6, 7])
            # Avoid the block while reaching the pre-grasp pose; the final
            # approach and closing must be allowed to make intended contact.
            set_block_obstacle(task, other, True)
            try:
                self._move((grasp[0], [grasp[1][0]]))
            finally:
                set_block_obstacle(task, other, False)
            self._move((grasp[0], grasp[1][1:]))
            self._move(task.open_gripper(arm))
            self._move(task.move_by_displacement(arm, z=0.1, move_axis='arm'))
        elif name == 'place':
            target = task.target_box.get_functional_point(1, 'pose')
            place = task.place_actor(task.box,
                target_pose=target,
                arm_tag=arm.opposite, functional_point_id=0, pre_dis=0.05, dis=0.,
                constrain='align', pre_dis_axis='fp')
            yaw = np.deg2rad(args['yaw_offset_deg'])
            if yaw:
                rotation = t3d.axangles.axangle2mat([0, 0, 1], yaw)
                pivot = np.asarray(target.p)
                for move in place[1]:
                    if move.action == 'move':
                        pose = np.asarray(move.target_pose, dtype=float)
                        position = pivot + rotation @ (pose[:3] - pivot)
                        orientation = rotation @ t3d.quaternions.quat2mat(pose[3:])
                        move.target_pose = position.tolist() + t3d.quaternions.mat2quat(orientation).tolist()
            self._move(task.back_to_origin(arm), place)
