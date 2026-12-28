"""Run one disturbed episode with an interactive RGB-only decision maker.

Each observation is printed as a JSON event. Send a single JSON decision on
stdin; the simulator remains paused until that decision is received.
"""
import argparse
import json
import sys
from pathlib import Path

import multiseed_visual_monitor as monitor


def interactive_model(image, stage, action, history, resume_check, camera):
    print(json.dumps({
        'event': 'observation', 'image': str(image.resolve()), 'stage': stage,
        'action': action, 'history': history, 'resume_check': resume_check,
        'camera': camera,
    }, ensure_ascii=False), flush=True)
    for line in sys.stdin:
        try:
            return monitor.parse_decision(line), {}
        except (ValueError, TypeError):
            print(json.dumps({'event': 'invalid_decision'}, ensure_ascii=False), flush=True)
    raise monitor.StopEpisode('interactive_input_closed')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--camera', choices=('head_camera', 'left_camera', 'right_camera'),
                        default='head_camera')
    args = parser.parse_args()
    result = monitor.run(args.seed, model=interactive_model, output_root=args.output,
                         camera=args.camera, initial_disturbance=True)
    print(json.dumps({'event': 'episode_finished', 'seed': args.seed,
                      'stop_reason': result['stop_reason'],
                      'observations': result['model_calls']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
