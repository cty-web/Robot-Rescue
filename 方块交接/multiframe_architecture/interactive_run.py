"""Use a human-supplied RGB decision in the existing multiframe controller."""
import argparse
import json
import sys
from pathlib import Path

from controller import run_episode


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
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run_episode(args.seed, InteractiveMonitor(), args.output)
    print(json.dumps({'event': 'finished', 'seed': args.seed,
                      'stop_reason': result['stop_reason']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
