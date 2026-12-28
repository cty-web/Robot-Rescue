"""Use a human-supplied RGB decision in the existing multiframe controller."""
import argparse
import json
import sys
from pathlib import Path

from controller import run_episode
from block_disturbance import add_plan_arguments, single_case
from gripper_release import add_release_argument, load_release


class InteractiveMonitor:
    last_usage = {}

    def decide(self, frames, stage, action, history):
        print(json.dumps({'event': 'observation', 'frames': [str(p) for p in frames],
                          'stage': stage, 'action': action, 'history': history},
                         ensure_ascii=False), flush=True)
        line = sys.stdin.readline()
        if not line:
            raise RuntimeError('interactive input closed')
        result = json.loads(line)
        if result['status'] == 'uncertain':
            result['actions'], result['resume'] = [], 'continue'
        return result


def main():
    parser = argparse.ArgumentParser()
    add_release_argument(parser)
    add_plan_arguments(parser)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--method', choices=('M','B2'), default='M')
    parser.add_argument('--sample-every', type=int, default=100)
    parser.add_argument('--normal', action='store_true', help='保留原生方块初始姿态')
    args = parser.parse_args()
    case = single_case(args, [args.seed])
    result = run_episode(args.seed, InteractiveMonitor(), args.output, method=args.method, continuous=True,
                         sample_every=args.sample_every, initial_disturbance=not args.normal,
                         release_config=load_release(args.release_config), disturbance_case=case)
    print(json.dumps({'event': 'finished', 'seed': args.seed,
                      'stop_reason': result['stop_reason']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
