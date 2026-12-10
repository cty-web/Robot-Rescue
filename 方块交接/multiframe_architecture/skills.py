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
    'return_to_start': {}, 'handover': {}, 'place': {'yaw_offset_deg': (0.0, -180.0, 180.0)},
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
            if action.get('contact', 'side') not in ('side', 'end'):
                raise ValueError('contact must be side or end')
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

    def _move(self, *actions):
        returned = self.task.move(*actions)
        if not self.task.plan_success:
            raise PlanningFailure('motion planning failed')
        if returned is not True:
            raise RuntimeError('motion planning or execution failed')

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

    def execute(self, action):
        action = validate_actions([action])[0]
        name = action['skill']
        args = {key: action.get(key, spec[0]) for key, spec in NUMERIC[name].items()}
        task, arm = self.task, self.arm
        if name == 'grasp':
            contact = [0, 1, 2, 3] if action.get('contact', 'side') == 'side' else [4, 5, 6, 7]
            self._move(task.grasp_actor(task.box, arm_tag=arm,
                pre_grasp_dis=args['pre_grasp_distance_m'], grasp_dis=args['grasp_distance_m'],
                contact_point_id=contact))
        elif name == 'small_end_grasp':
            self._small_end_grasp(**args)
        elif name == 'align_held_x':
            box = task.box.get_pose()
            axis = t3d.quaternions.quat2mat(box.q)[:, 2]
            yaw = -np.arctan2(axis[1], axis[0])
            yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2
            rotation = t3d.axangles.axangle2mat([0, 0, 1], yaw)
            ee = np.asarray(task.get_arm_pose(arm), dtype=float)
            target_position = np.asarray(box.p) + rotation @ (ee[:3] - np.asarray(box.p))
            target_rotation = rotation @ t3d.quaternions.quat2mat(ee[3:])
            target = target_position.tolist() + t3d.quaternions.mat2quat(target_rotation).tolist()
            self.x_alignment_diagnostics = {'box_before': np.asarray(box.p).tolist(),
                                            'axis_before': axis.tolist(),
                                            'yaw_deg': float(np.degrees(yaw)),
                                            'target_ee_pose': target}
            try:
                self._move((arm, [Action(arm, 'move', target_pose=target)]))
            finally:
                box = task.box.get_pose()
                self.x_alignment_diagnostics['box_after'] = np.asarray(box.p).tolist()
                self.x_alignment_diagnostics['axis_after'] = t3d.quaternions.quat2mat(box.q)[:, 2].tolist()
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
