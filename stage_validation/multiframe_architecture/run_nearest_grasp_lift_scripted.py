"""Run nearest-contact grasp followed by a lift, without visual decisions."""
import argparse
import json
from functools import partial
from pathlib import Path

import controller
from run_far_retry import far_horizontal
from run_rotation_before_lift_scripted import FeedbackOnlyMonitor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--lift-distance', type=float, default=0.10)
    parser.add_argument('--rotate-and-adjust', action='store_true')
    args = parser.parse_args()
    controller.disturb = partial(far_horizontal, x=-0.20, y=0.06, yaw_deg=60.0)
    result = controller.run_episode(3, FeedbackOnlyMonitor(), args.output,
                                    camera='head_camera', scene_a=False, slip_every=0,
                                    lift_distance_m=args.lift_distance,
                                    grasp_contact='nearest', end_after_lift=not args.rotate_and_adjust,
                                    rotate_after_lift=args.rotate_and_adjust,
                                    end_after_adjust=args.rotate_and_adjust)
    result['high_level'] = 'fixed sequence with skill-feedback-only stop; no visual decisions'
    result['vision_judgment_performed'] = False
    path = args.output.resolve() / 'seed_3' / 'result.json'
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'event': 'finished', 'stop_reason': result['stop_reason']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
