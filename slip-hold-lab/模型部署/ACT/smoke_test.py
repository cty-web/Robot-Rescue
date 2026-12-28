"""One-action ACT/RoboTwin wiring check; not an episode success evaluation."""
import argparse
import json
import random
import sys
import traceback
from pathlib import Path

import numpy as np
from PIL import Image
import yaml

from act_bottle import ACTBottlePolicy, ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=8)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    task = None
    result = {'task': 'adjust_bottle', 'seed': args.seed, 'purpose': 'one_action_wiring_check',
              'full_episode_evaluated': False,
              'simulator_checks_success_during_take_action': True, 'action_steps': 0}
    try:
        robotwin = ROOT / 'RoboTwin'
        sys.path.insert(0, str(robotwin))
        from envs.adjust_bottle import adjust_bottle
        cfg = yaml.safe_load((robotwin / 'env_cfg/task_config/demo_clean.yml').read_text())
        robot_dir = robotwin / 'assets/embodiments/aloha-agilex'
        robot_cfg = yaml.safe_load((robot_dir / 'config.yml').read_text())
        cfg.update(task_name='adjust_bottle', task_config='act_wiring_check',
                   left_robot_file=str(robot_dir), right_robot_file=str(robot_dir),
                   left_embodiment_config=robot_cfg, right_embodiment_config=robot_cfg,
                   dual_arm_embodied=True, render_freq=0, collect_data=False,
                   save_data=False, need_plan=True, save_path=str(out))
        random.seed(args.seed)
        task = adjust_bottle()
        task.setup_demo(now_ep_num=0, seed=args.seed, **cfg)
        observation = task.get_obs()
        Image.fromarray(observation['observation']['head_camera']['rgb']).save(out / 'before.png')
        result['camera_shapes'] = {name: list(observation['observation'][name]['rgb'].shape)
                                   for name in ACTBottlePolicy.CAMERA_NAMES}
        model = ACTBottlePolicy()
        model.reset()
        action = model.get_action(observation)
        result['action_shape'] = list(action.shape)
        result['action_finite'] = bool(np.all(np.isfinite(action)))
        task.take_action(action.tolist())
        result['action_steps'] = task.take_action_cnt
        after = task.get_obs()
        Image.fromarray(after['observation']['head_camera']['rgb']).save(out / 'after.png')
        result['status'] = 'one_action_completed' if task.take_action_cnt == 1 else 'action_not_executed'
    except Exception as exc:
        result.update(status='error', error=f'{type(exc).__name__}: {exc}')
        (out / 'error.txt').write_text(traceback.format_exc())
    finally:
        if task is not None and hasattr(task, 'scene'):
            try:
                task.close_env()
            except Exception as exc:
                result['close_error'] = f'{type(exc).__name__}: {exc}'
        (out / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0 if result['status'] == 'one_action_completed' else 1


if __name__ == '__main__':
    sys.exit(main())
