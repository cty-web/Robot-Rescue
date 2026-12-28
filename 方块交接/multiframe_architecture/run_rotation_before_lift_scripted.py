"""Run the requested fixed sequence without visual high-level decisions."""
import argparse
import json
from functools import partial
from pathlib import Path

import controller
from run_far_retry import far_horizontal


class FeedbackOnlyMonitor:
    last_usage = {}

    def decide(self, frames, stage, action, history):
        failed = action.get('type') == 'skill_failed'
        decision = {'status': 'failed' if failed else 'running',
                    'evidence': '技能报告失败，停止固定流程。' if failed else '固定流程继续；未进行视觉判断。',
                    'actions': [], 'resume': 'continue'}
        print(json.dumps({'stage': stage, 'action': action, 'decision': decision}, ensure_ascii=False), flush=True)
        return decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--lift-distance', type=float, default=0.10)
    args = parser.parse_args()
    controller.disturb = partial(far_horizontal, x=-0.20, y=0.06, yaw_deg=60.0)
    result = controller.run_episode(3, FeedbackOnlyMonitor(), args.output,
                                    camera='head_camera', scene_a=False, slip_every=0,
                                    lift_distance_m=args.lift_distance,
                                    rotate_before_lift=True, end_after_adjust=True)
    result['high_level'] = 'fixed sequence with skill-feedback-only stop; no visual decisions'
    result['vision_judgment_performed'] = False
    path = args.output.resolve() / 'seed_3' / 'result.json'
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'event': 'finished', 'stop_reason': result['stop_reason']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
