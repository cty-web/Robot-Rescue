"""Run the previous far-horizontal setup with an interactive visual monitor."""
import argparse
import json
from functools import partial
from pathlib import Path

import controller
from interactive_run import InteractiveMonitor
from run_far_retry import far_horizontal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--robot-dir', type=Path, help='isolated robot planner configuration')
    parser.add_argument('--max-recoveries', type=int, default=3)
    parser.add_argument('--x', type=float, default=-0.20)
    parser.add_argument('--y', type=float, default=0.23)
    parser.add_argument('--yaw-deg', type=float, default=-75.0)
    parser.add_argument('--lift-distance', type=float, default=0.1)
    parser.add_argument('--rotate-before-lift', action='store_true')
    parser.add_argument('--end-after-adjust', action='store_true')
    args = parser.parse_args()
    controller.disturb = partial(far_horizontal, x=args.x, y=args.y, yaw_deg=args.yaw_deg)
    result = controller.run_episode(3, InteractiveMonitor(), args.output,
                                    camera='head_camera', scene_a=False,
                                    robot_dir=args.robot_dir, max_recoveries=args.max_recoveries,
                                    lift_distance_m=args.lift_distance,
                                    rotate_before_lift=args.rotate_before_lift,
                                    end_after_adjust=args.end_after_adjust)
    result['high_level'] = 'Codex interactive visual monitor'
    result['high_level_inputs'] = 'single-camera RGB frames, stage, skill feedback, and public history; no scene A truth'
    path = args.output.resolve() / 'seed_3' / 'result.json'
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'event': 'finished', 'seed': 3,
                      'stop_reason': result['stop_reason']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
