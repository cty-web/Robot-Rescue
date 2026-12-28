"""Run a recorded episode with all action choices and judgments supplied interactively."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

from controller import EpisodeStop, FrameScene, setup
import math
import sapien
from envs.utils import ArmTag
from skills import SkillExecutor, validate_actions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve() / f'seed_{args.seed}'
    out.mkdir(parents=True, exist_ok=False)
    record = {'seed': args.seed, 'camera': 'head_camera', 'decisions': [], 'actions': []}
    task = scene = None
    started = time.monotonic()
    try:
        task = setup(args.seed, out)
        scene = FrameScene(task.scene, task, out, 'head_camera', 4, 50, 20000)
        task.scene = scene
        original = task.box.get_pose()
        task.box.actor.set_pose(sapien.Pose([-0.15, float(original.p[1]), 0.77 + task.table_z_bias],
                                           [math.sqrt(0.5), 0, math.sqrt(0.5), 0]))
        body = task.box.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        body.set_linear_velocity([0, 0, 0])
        body.set_angular_velocity([0, 0, 0])
        scene.capture_video()
        for _ in range(150):
            scene.step()
        record['disturbance'] = {'type': 'initial_horizontal'}
        arm = ArmTag('left' if task.box.get_pose().p[0] < 0 else 'right')
        executor = SkillExecutor(task, arm)
        scene.capture()
        while len(scene.frames) < 4:
            scene.step()
        scene.capture()
        initial_frame = scene.frames[-1]
        grasp = {'skill': 'grasp', 'target': 'current_target', 'contact': 'side',
                 'pre_grasp_distance_m': 0.07}
        executor.execute(grasp)
        record['actions'].append({'action': grasp, 'physics_step': scene.steps, 'error': None,
                                  'source': 'fixed_pre_failure'})
        scene.capture()
        lift_start = scene.steps
        lift_start_index = len(scene.frame_records) - 1
        original_step = scene.step
        injection = {'lift_start_step': lift_start, 'trigger_after_lift_steps': 100}
        def interrupting_step():
            if scene.steps - lift_start >= 100:
                if 'open_command_step' not in injection:
                    injection['open_command_step'] = scene.steps
                task.robot.set_gripper(1.0, str(arm), gripper_eps=0)
            original_step()
        scene.step = interrupting_step
        lift = {'skill': 'lift', 'target': 'current_target', 'distance_m': 0.1}
        try:
            executor.execute(lift)
        finally:
            scene.step = original_step
        injection['lift_end_step'] = scene.steps
        record['injection'] = injection
        record['actions'].append({'action': lift, 'physics_step': scene.steps, 'error': None,
                                  'source': 'fixed_pre_failure'})
        scene.capture()
        samples = scene.frame_records[lift_start_index:]
        indices = sorted(set([0, len(samples) // 3, 2 * len(samples) // 3, len(samples) - 1]))
        frames = [out / samples[i]['image'] for i in indices]
        last_action = {'type': 'lift_interrupted_by_open_gripper', 'injection': injection,
                       'initial_frame': str(initial_frame)}
        while True:
            print(json.dumps({'event': 'observation', 'frames': [str(p) for p in frames],
                              'last_action': last_action}, ensure_ascii=False), flush=True)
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
                try:
                    executor.execute(action)
                except EpisodeStop:
                    raise
                except Exception as exc:
                    error = f'{type(exc).__name__}: {exc}'
                    task.plan_success = True
                record['actions'].append({'action': action, 'physics_step': scene.steps, 'error': error})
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
