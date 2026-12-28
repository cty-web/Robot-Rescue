"""Run the original adjust_bottle fixed sequence with recorded RGB frames."""
import argparse
import json
import random
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ROBOTWIN = ROOT / 'RoboTwin'
sys.path.insert(0, str(ROOT))
from gripper_release import GripperRelease, add_release_argument, load_release
sys.path.insert(0, str(ROBOTWIN))


def main():
    parser = argparse.ArgumentParser()
    add_release_argument(parser)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = load_release(args.release_config)
    release = GripperRelease(config, args.seed) if config else None
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    record = {'task': 'adjust_bottle', 'seed': args.seed, 'mode': 'fixed_original', 'stages': []}
    if release:
        record['gripper_release'] = release.report
    task = scene = writer = None
    started = time.monotonic()
    try:
        import cv2
        from PIL import Image
        import yaml
        from envs.adjust_bottle import adjust_bottle
        from envs.utils import ArmTag
        cfg = yaml.safe_load((ROBOTWIN / 'env_cfg/task_config/demo_clean.yml').read_text())
        robot_dir = ROBOTWIN / 'assets/embodiments/aloha-agilex'
        robot_cfg = yaml.safe_load((robot_dir / 'config.yml').read_text())
        cfg.update(task_name='adjust_bottle', task_config='fixed_bottle',
                   left_robot_file=str(robot_dir), right_robot_file=str(robot_dir),
                   left_embodiment_config=robot_cfg, right_embodiment_config=robot_cfg,
                   dual_arm_embodied=True, render_freq=0, collect_data=False,
                   save_data=False, need_plan=True, save_path=str(out))
        random.seed(args.seed)
        task = adjust_bottle()
        task.setup_demo(now_ep_num=0, seed=args.seed, **cfg)
        class RecordingScene:
            def __init__(self, original):
                self.original, self.steps = original, 0
            def __getattr__(self, name):
                return getattr(self.original, name)
            def step(self):
                nonlocal writer
                if release:
                    release.step(self.steps, self.original.step)
                else:
                    self.original.step()
                self.steps += 1
                if self.steps % 25 == 0:
                    task._update_render()
                    task.cameras.update_picture()
                    rgb = task.cameras.get_rgb()['head_camera']['rgb']
                    frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    if writer is None:
                        h, w = frame.shape[:2]
                        writer = cv2.VideoWriter(str(out / 'episode.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10.0, (w, h))
                        if not writer.isOpened():
                            raise RuntimeError('could not open video writer')
                    writer.write(frame)
        scene = RecordingScene(task.scene)
        task.scene = scene
        arm = ArmTag('right' if task.qpose_tag == 1 else 'left')
        record['arm'] = str(arm)
        def capture(name):
            task._update_render()
            task.cameras.update_picture()
            Image.fromarray(task.cameras.get_rgb()['head_camera']['rgb']).save(out / (name + '.png'))
        def stage(name, action):
            entry = {'name': name, 'start_step': scene.steps}
            record['stages'].append(entry)
            if release:
                release.begin(task,'adjust_to_target' if name == 'adjust' else name,scene.steps)
            try:
                result = task.move(action())
                if result is not True or not task.plan_success:
                    raise RuntimeError('motion planning or execution failed')
                entry['returned'] = True
            finally:
                if release:
                    release.end(scene.steps)
                entry['end_step'] = scene.steps
            capture(name)
        capture('initial')
        stage('grasp', lambda: task.grasp_actor(task.bottle, arm_tag=arm, pre_grasp_dis=0.1))
        stage('lift', lambda: task.move_by_displacement(arm, z=0.1, move_axis='arm'))
        target = task.right_target_pose if str(arm) == 'right' else task.left_target_pose
        stage('adjust', lambda: task.place_actor(task.bottle, target_pose=target, arm_tag=arm,
                                                functional_point_id=0, pre_dis=0.0, is_open=False))
        record['task_success'] = bool(task.check_success())
        record['stop_reason'] = 'fixed_sequence_completed'
    except Exception as exc:
        record['stop_reason'] = 'error'
        record['error'] = f'{type(exc).__name__}: {exc}'
        record['traceback'] = traceback.format_exc()
    finally:
        record['elapsed_seconds'] = round(time.monotonic() - started, 3)
        if scene is not None:
            record['physics_steps'] = scene.steps
            task.scene = scene.original
        if writer is not None:
            writer.release()
        if task is not None and hasattr(task, 'scene'):
            try:
                task.close_env()
            except Exception as exc:
                record['close_error'] = f'{type(exc).__name__}: {exc}'
        (out / 'result.json').write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
        print(json.dumps(record, indent=2, ensure_ascii=False), flush=True)
    return 0 if record['stop_reason'] == 'fixed_sequence_completed' else 1


if __name__ == '__main__':
    sys.exit(main())
