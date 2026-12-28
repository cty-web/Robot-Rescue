"""One recorded table-first, open-gripper approach in the existing seed-3 scene."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import sapien
import transforms3d as t3d

from controller import FrameScene, setup
from envs.utils import ArmTag
from skills import SkillExecutor

out = Path('../stage_validation/历史实验/table_level_open_approach_seed3/seed_3').resolve()
out.mkdir(parents=True, exist_ok=False)
record = {'seed': 3, 'camera': 'head_camera', 'phases': [], 'planner_calls': []}
task = scene = None
try:
    task = setup(3, out)
    scene = FrameScene(task.scene, task, out, 'head_camera', 4, 50, 20000)
    task.scene = scene
    original = task.box.get_pose()
    center = np.array([-0.15, float(original.p[1]), 0.77 + task.table_z_bias])
    camera = np.array(task.cameras.static_camera_info_list[task.cameras.head_camera_id]['position'])
    axis = camera - center
    axis[2] = 0
    axis /= np.linalg.norm(axis)
    center -= 0.20 * axis
    up = np.array([0.0, 0.0, 1.0])
    rotation = np.column_stack((up, np.cross(axis, up), axis))
    quaternion = t3d.quaternions.mat2quat(rotation)
    task.box.actor.set_pose(sapien.Pose(center, quaternion))
    body = task.box.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
    body.set_linear_velocity([0, 0, 0])
    body.set_angular_velocity([0, 0, 0])
    scene.capture_video()
    for _ in range(200):
        scene.step()
    scene.capture()
    arm = ArmTag('left' if task.box.get_pose().p[0] < 0 else 'right')
    executor = SkillExecutor(task, arm)
    side = str(arm)
    plan = getattr(task.robot, f'{side}_plan_path')
    def traced_plan(target_pose, *args, **kwargs):
        result = plan(target_pose, *args, **kwargs)
        record['planner_calls'].append({'target_pose': np.asarray(target_pose).tolist(),
                                        'status': str(result.get('status'))})
        return result
    setattr(task.robot, f'{side}_plan_path', traced_plan)
    finger_names = {f'{"fl" if side == "left" else "fr"}_link7',
                    f'{"fl" if side == "left" else "fr"}_link8'}
    def finger_contacts():
        pairs = []
        for contact in scene.get_contacts():
            names = [body.entity.name for body in contact.bodies]
            if any(name in finger_names for name in names):
                pairs.append(names)
        return pairs
    phase_contacts = {}
    original_step = scene.step
    def monitored_step():
        original_step()
        for names in finger_contacts():
            pair = tuple(sorted(names))
            entry = phase_contacts.setdefault(pair, {'count': 0, 'first_step': scene.steps})
            entry['count'] += 1
            entry['last_step'] = scene.steps
    scene.step = monitored_step
    def snapshot():
        pose = task.box.get_pose()
        return {'physics_step': scene.steps, 'tcp_pose': getattr(task.robot, f'get_{side}_tcp_pose')(),
                'box_position': pose.p.tolist(), 'finger_contacts': finger_contacts()}
    def phase(name, action):
        phase_contacts.clear()
        item = {'phase': name, 'before': snapshot()}
        record['phases'].append(item)
        try:
            executor._move(action)
            for _ in range(125):
                scene.step()
            item['returned'] = True
        finally:
            item['after'] = snapshot()
            item['observed_contacts'] = [{'pair': list(pair), **values} for pair, values in phase_contacts.items()]
            scene.capture()
    phase('open_gripper', task.open_gripper(arm))
    box = task.box.get_pose()
    rot = t3d.quaternions.quat2mat(box.q)
    long_axis = rot[:, 2]
    jaw = np.cross(up, long_axis)
    jaw /= np.linalg.norm(jaw)
    half = float(task.box.config['scale'][2])
    ee = np.asarray(task.get_arm_pose(arm)[:3])
    sign = min((1, -1), key=lambda s: np.linalg.norm(np.asarray(box.p) + s * half * long_axis - ee))
    tool_axis = -sign * long_axis
    orient = np.column_stack((tool_axis, jaw, np.cross(tool_axis, jaw)))
    quat = t3d.quaternions.mat2quat(orient).tolist()
    contact = np.asarray(box.p) + sign * 0.7 * half * long_axis
    pre = contact - (0.12 + 0.07) * tool_axis
    # link7/8 collision meshes extend approximately 30.6 mm around the
    # horizontal finger centre. The physical table top is at 0.74 + bias.
    pre[2] = 0.74 + task.table_z_bias + 0.0306
    record['geometry'] = {'table_top_z': 0.74 + task.table_z_bias, 'finger_half_height_m': 0.0306,
                          'table_wrist_goal': pre.tolist() + quat,
                          'block_initial_center': np.asarray(box.p).tolist()}
    # Initialise directly at the near-table pose; this is an initial-state
    # placement, not a simulated trajectory from the robot's home pose.
    initial = traced_plan(pre.tolist() + quat)
    if initial.get('status') != 'Success':
        raise RuntimeError('near-table initial pose planning failed')
    robot = task.robot
    entity = getattr(robot, f'{side}_entity')
    joint_names = [joint.get_name() for joint in entity.get_active_joints()]
    indices = [joint_names.index(name) for name in getattr(robot, f'{side}_arm_joints_name')]
    qpos = np.asarray(entity.get_qpos()).copy()
    qpos[indices] = initial['position'][-1]
    entity.set_qpos(qpos)
    robot.set_arm_joints(initial['position'][-1], np.zeros(len(indices)), side)
    record['initialization'] = {'method': 'set_robot_joint_positions_from_curobo',
                                'target_wrist_pose': pre.tolist() + quat,
                                'joint_positions': np.asarray(initial['position'][-1]).tolist(),
                                'physics_step': scene.steps}
    scene.capture_video()
    scene.capture()
    phase_contacts.clear()
    for _ in range(125):
        scene.step()
    record['initialization']['settled'] = snapshot()
    record['initialization']['observed_contacts'] = [
        {'pair': list(pair), **values} for pair, values in phase_contacts.items()]
    record['table_contact_observed_at_start'] = any(
        'table' in x['pair'] for x in record['initialization']['observed_contacts'])
    phase('approach_block', task.move_by_displacement(arm, x=float(0.07 * tool_axis[0]),
                                                     y=float(0.07 * tool_axis[1]), z=0))
    record['stop_reason'] = 'approach_completed'
except Exception as exc:
    record['stop_reason'] = 'error'
    record['error'] = f'{type(exc).__name__}: {exc}'
finally:
    if scene is not None:
        record['physics_steps'] = scene.steps
        scene.capture_video()
        if scene.video_writer is not None:
            scene.video_writer.release()
        task.scene = scene.scene
    if task is not None:
        task.close_env()
    if scene is not None and scene.video_frames:
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(out / 'raw.mp4'),
                        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                        str(out / 'episode.mp4')], check=True, timeout=120)
        record['video'] = 'episode.mp4'
    (out / 'result.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({'event': 'finished', 'stop_reason': record['stop_reason'],
                  'error': record.get('error'), 'output': str(out)}, ensure_ascii=False), flush=True)
