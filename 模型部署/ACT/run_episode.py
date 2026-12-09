"""Run the locally deployed single-task ACT policy in RoboTwin simulation."""
import argparse
import json
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path

import cv2
import imageio_ffmpeg
import yaml

from act_bottle import ACTBottlePolicy, ACTHandoverPolicy, ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=('adjust_bottle', 'handover_block'), default='adjust_bottle')
    parser.add_argument('--seed', type=int, default=8)
    parser.add_argument('--max-actions', type=int, default=None,
                        help='defaults to the task configured episode limit')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.max_actions is not None and not 1 <= args.max_actions <= 800:
        parser.error('max-actions must be between 1 and 800')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    result = {'task': args.task, 'seed': args.seed, 'max_actions': args.max_actions,
              'policy': ('Avada11/RoboTwin-Model-AgileX-ACT' if args.task == 'adjust_bottle'
                         else 'Avakn/robotwin2-checkpoints'),
              'policy_seed': 100 if args.task == 'adjust_bottle' else 1,
              'purpose': 'single_task_deployment_validation', 'task_success': None,
              'action_count': 0, 'actions': []}
    task = writer = None
    start = time.monotonic()
    try:
        robotwin = ROOT / 'RoboTwin'
        sys.path.insert(0, str(robotwin))
        from envs.adjust_bottle import adjust_bottle
        from envs.handover_block import handover_block
        cfg = yaml.safe_load((robotwin / 'env_cfg/task_config/demo_clean.yml').read_text())
        robot_dir = robotwin / 'assets/embodiments/aloha-agilex'
        robot_cfg = yaml.safe_load((robot_dir / 'config.yml').read_text())
        cfg.update(task_name=args.task, task_config='act_deployment_validation',
                   left_robot_file=str(robot_dir), right_robot_file=str(robot_dir),
                   left_embodiment_config=robot_cfg, right_embodiment_config=robot_cfg,
                   dual_arm_embodied=True, render_freq=0, collect_data=False,
                   save_data=False, need_plan=True, eval_mode=True, save_path=str(out))
        random.seed(args.seed)
        task = (adjust_bottle if args.task == 'adjust_bottle' else handover_block)()
        task.setup_demo(now_ep_num=0, seed=args.seed, **cfg)
        max_actions = min(args.max_actions or task.step_lim, task.step_lim)
        result['max_actions'] = max_actions
        model = (ACTBottlePolicy if args.task == 'adjust_bottle' else ACTHandoverPolicy)()
        model.reset()
        obs = task.get_obs()
        image = obs['observation']['head_camera']['rgb']
        h, w = image.shape[:2]
        raw_path = out / 'episode_raw.mp4'
        writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (w, h))
        if not writer.isOpened():
            raise RuntimeError('Could not create video')
        writer.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        for step in range(max_actions):
            action = model.get_action(obs)
            result['actions'].append(action.tolist())
            task.take_action(action.tolist())
            result['action_count'] = task.take_action_cnt
            obs = task.get_obs()
            writer.write(cv2.cvtColor(obs['observation']['head_camera']['rgb'], cv2.COLOR_RGB2BGR))
            if (step + 1) % 20 == 0:
                print(f'ACT actions: {step + 1}/{max_actions}', flush=True)
            if task.eval_success:
                break
        result['task_success'] = bool(task.check_success())
        result['stop_reason'] = 'task_success' if result['task_success'] else 'action_limit'
    except Exception as exc:
        result.update(stop_reason='error', error=f'{type(exc).__name__}: {exc}')
        (out / 'error.txt').write_text(traceback.format_exc())
    finally:
        result['elapsed_seconds'] = round(time.monotonic() - start, 3)
        if writer is not None:
            writer.release()
        if task is not None and hasattr(task, 'scene'):
            try:
                task.close_env()
            except Exception as exc:
                result['close_error'] = f'{type(exc).__name__}: {exc}'
        raw = out / 'episode_raw.mp4'
        if raw.exists():
            try:
                subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-i', str(raw),
                                '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                                str(out / 'episode.mp4')], check=True, capture_output=True, timeout=120)
                result['video'] = 'episode.mp4'
                result['video_sampling'] = 'one frame per model action, played at 10 FPS'
            except Exception as exc:
                result['video_error'] = f'{type(exc).__name__}: {exc}'
        (out / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
        print('\n' + json.dumps({k: v for k, v in result.items() if k != 'actions'}, ensure_ascii=False, indent=2),
              flush=True)
    return 0 if result.get('stop_reason') in ('task_success', 'action_limit') else 1


if __name__ == '__main__':
    sys.exit(main())
