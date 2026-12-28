"""Run a recorded episode with all action choices and judgments supplied interactively."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

from controller import EpisodeStop, FrameScene, setup
import numpy as np
import sapien
import transforms3d as t3d
from envs.utils import ArmTag
from skills import SkillExecutor, validate_actions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--x', type=float, required=True)
    parser.add_argument('--y', type=float, required=True)
    parser.add_argument('--yaw-deg', type=float, required=True)
    args = parser.parse_args()
    out = args.output.resolve() / f'seed_{args.seed}'
    out.mkdir(parents=True, exist_ok=False)
    record = {'scene': 'A', 'truth_access': 'all simulator state', 'seed': args.seed, 'camera': 'head_camera', 'decisions': [], 'actions': []}
    task = scene = None
    started = time.monotonic()
    try:
        task = setup(args.seed, out)
        scene = FrameScene(task.scene, task, out, 'head_camera', 4, 50, 20000)
        task.scene = scene
        scene.capture_video()
        center = np.array([args.x, args.y, 0.77 + task.table_z_bias])
        yaw = np.deg2rad(args.yaw_deg)
        axis = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        up = np.array([0.0, 0.0, 1.0])
        rotation = np.column_stack((up, np.cross(axis, up), axis))
        quaternion = t3d.quaternions.mat2quat(rotation)
        task.box.actor.set_pose(sapien.Pose(center, quaternion))
        body = task.box.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        body.set_linear_velocity([0, 0, 0])
        body.set_angular_velocity([0, 0, 0])
        scene.capture_video()
        for _ in range(150):
            scene.step()
        record['disturbance'] = {'type': 'manual_far_horizontal', 'yaw_deg': args.yaw_deg,
                                 'initial_position': center.tolist(),
                                 'initial_quaternion_wxyz': quaternion.tolist()}
        arm = ArmTag('left' if task.box.get_pose().p[0] < 0 else 'right')
        executor = SkillExecutor(task, arm)
        finger_names = {'fl_link7', 'fl_link8'}
        phase_contacts = {}
        original_step = scene.step
        def monitored_step():
            original_step()
            for contact in scene.get_contacts():
                names = sorted(body.entity.name for body in contact.bodies)
                if any(name in finger_names for name in names):
                    pair = tuple(names)
                    entry = phase_contacts.setdefault(pair, {'count': 0, 'first_step': scene.steps})
                    entry['count'] += 1
                    entry['last_step'] = scene.steps
        scene.step = monitored_step
        record['planner_calls'] = []
        record['curobo_status'] = []
        for traced_side in ('left', 'right'):
            motion_gen = getattr(task.robot, f'{traced_side}_planner').motion_gen
            original_single = motion_gen.plan_single
            def traced_single(*args, _original=original_single, _side=traced_side, **kwargs):
                result = _original(*args, **kwargs)
                status = str(result.status)
                record['curobo_status'].append({'arm': _side, 'physics_step': scene.steps,
                                                'status': status})
                print(json.dumps({'event': 'planner_status', 'arm': _side,
                                  'physics_step': scene.steps, 'status': status}), flush=True)
                return result
            motion_gen.plan_single = traced_single
        for side in ('left', 'right'):
            original_plan = getattr(task.robot, f'{side}_plan_path')
            def traced_plan(target_pose, *args, _original=original_plan, _side=side, **kwargs):
                result = _original(target_pose, *args, **kwargs)
                entry = {'arm': _side, 'target_pose': np.asarray(target_pose).tolist(),
                         'status': str(result.get('status')),
                         'actual_joint_qpos': np.asarray(getattr(task.robot, f'{_side}_entity').get_qpos()).tolist(),
                         'actual_ee_pose': task.get_arm_pose(ArmTag(_side)),
                         'box_position': task.box.get_pose().p.tolist(),
                         'box_quaternion': task.box.get_pose().q.tolist()}
                record['planner_calls'].append(entry)
                return result
            setattr(task.robot, f'{side}_plan_path', traced_plan)
        scene.capture()
        while len(scene.frames) < 4:
            scene.step()
        frames = list(scene.frames)
        last_action = {'type': 'initial_observation'}
        def snapshot():
            box = task.box.get_pose()
            axis = t3d.quaternions.quat2mat(box.q)[:, 2]
            return {'box_position': box.p.tolist(), 'box_axis': axis.tolist(),
                    'box_x_angle_deg': float(np.degrees(np.arccos(np.clip(abs(axis[0]), 0, 1)))),
                    'left_gripper': float(task.robot.get_left_gripper_val()),
                    'right_gripper': float(task.robot.get_right_gripper_val()),
                    'task_success': bool(task.check_success())}
        while True:
            print(json.dumps({'event': 'observation', 'frames': [str(p) for p in frames],
                              'last_action': last_action, 'state': snapshot()}, ensure_ascii=False), flush=True)
            line = sys.stdin.readline()
            if not line:
                raise RuntimeError('interactive input closed')
            decision = json.loads(line)
            actions = validate_actions(decision.get('actions', []))
            record['decisions'].append({'physics_step': scene.steps,
                                        'frames': [p.name for p in frames], **decision})
            if decision.get('finish'):
                record['stop_reason'] = 'manual_judgment'
                break
            if not actions:
                raise ValueError('supply actions or finish')
            scene.capture()
            start = len(scene.frame_records) - 1
            error = None
            for action in actions:
                phase_contacts.clear()
                box_before = task.box.get_pose().p.tolist()
                try:
                    executor.execute(action)
                except EpisodeStop:
                    raise
                except Exception as exc:
                    error = f'{type(exc).__name__}: {exc}'
                    task.plan_success = True
                item = {'action': action, 'physics_step': scene.steps, 'error': error, 'state': snapshot(),
                        'box_before': box_before, 'box_after': task.box.get_pose().p.tolist(),
                        'finger_contacts': [{'pair': list(pair), **values} for pair, values in phase_contacts.items()]}
                if action['skill'] == 'align_held_x':
                    item['x_alignment'] = executor.x_alignment_diagnostics
                    print(json.dumps({'event': 'x_alignment', **executor.x_alignment_diagnostics}), flush=True)
                if action['skill'] == 'retreat_gripper':
                    item['retreat'] = executor.retreat_diagnostics
                if action['skill'] == 'small_end_grasp':
                    item['height_alignment'] = executor.small_end_alignment
                record['actions'].append(item)
                if error:
                    break
            scene.capture()
            samples = scene.frame_records[start:]
            previous = samples[:-1] or samples[:1]
            if len(previous) > 3:
                previous = [previous[i * (len(previous) - 1) // 2] for i in range(3)]
            frames = [out / item['image'] for item in previous]
            final = out / samples[-1]['image']
            marked = out / f'{"failed" if error else "completed"}_{len(record["actions"]):05d}.png'
            with Image.open(final) as image:
                image = image.convert('RGB')
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, image.height - 20, image.width, image.height), fill='black')
            draw.text((4, image.height - 18), f'SKILL {"FAILED" if error else "COMPLETE"}: {action["skill"]}', fill='white')
            image.save(marked)
            frames.append(marked)
            last_action = {'actions': actions, 'last_executed': action, 'error': error}
    except EpisodeStop as exc:
        record['stop_reason'] = str(exc)
    except Exception as exc:
        record['stop_reason'] = 'error'
        record['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        record['elapsed_seconds'] = round(time.monotonic() - started, 3)
        if scene is not None:
            record['physics_steps'] = scene.steps
            record['frames'] = scene.frame_records
            scene.capture_video()
            if scene.video_writer is not None:
                scene.video_writer.release()
            task.scene = scene.scene
        if task is not None:
            record['task_success'] = bool(task.check_success())
            task.close_env()
        if scene is not None and scene.video_frames:
            subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(out / 'raw.mp4'),
                            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                            str(out / 'episode.mp4')], check=True, timeout=120)
            record['video'] = 'episode.mp4'
        (out / 'result.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'event': 'finished', 'stop_reason': record['stop_reason'],
                      'output': str(out)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
