"""Fixed-policy simulator probes, not B2/M or model-recovery evaluations."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'RoboTwin'))

import run_multiframe_fixed
from block_disturbance import BlockDisturbance
from envs.adjust_bottle import adjust_bottle


class OffsetBottle(adjust_bottle):
    """Shift the first native grasp target pair; normal motion planning remains active."""
    probe = {'status': 'not_reached', 'offset_m': [0.03, 0.0, 0.0]}

    def choose_grasp_pose(self, actor, *args, **kwargs):
        pair = super().choose_grasp_pose(actor, *args, **kwargs)
        if actor is not self.bottle or self.probe['status'] != 'not_reached':
            return pair
        if not pair or any(p is None for p in pair):
            self.probe['status'] = 'nominal_target_unavailable'
            return pair
        original = [[float(x) for x in p] for p in pair]
        shifted = [[float(x) + (0.03 if i == 0 else 0.0)
                    for i, x in enumerate(p)] for p in original]
        self.probe.update(status='targets_shifted', nominal_targets=original,
                          shifted_targets=shifted)
        return tuple(shifted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('mask', 'offset'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    callback = None
    task_class = None
    probe = {'mode': args.mode, 'seed': 0, 'model_called': False,
             'scope': 'fixed-policy injection probe, not B2/M'}
    if args.mode == 'mask':
        case = {'case_id': 1, 'scene_seed': 0, 'group': 'G2', 'mask': 'black_rgb',
                'start_step': 650, 'duration_steps': 200}
        disturbance = BlockDisturbance(case, 0)
        probe.update(case=case, inputs=[], simulated_detection_windows=[])

        def callback(folder, entry):
            step = entry['physics_step']
            if entry['kind'] != 'during' or step % 100:
                return
            raw = folder / entry['path']
            target = disturbance.sample(step, raw)
            probe['inputs'].append({'step': step, 'raw': entry['path'],
                                    'input': str(target.relative_to(folder)),
                                    'masked': target in disturbance.masked})
            if step % 400 == 0:
                window = probe['inputs'][-4:]
                if len(window) == 4:
                    probe['simulated_detection_windows'].append({
                        'step': step, 'B2': [window[-1]['input']],
                        'M': [x['input'] for x in window]})
    else:
        task_class = OffsetBottle

    code = run_multiframe_fixed.main(
        ['--seed', '0', '--sample-every', '100', '--output', str(out)],
        task_class=task_class, frame_callback=callback)
    result = json.loads((out / 'result.json').read_text())
    if args.mode == 'mask':
        disturbance.finish(result.get('physics_steps', 0), None)
        probe['disturbance'] = disturbance.report
    else:
        probe.update(OffsetBottle.probe)
        probe['grasp_stage'] = next((x for x in result['stages'] if x['name'] == 'grasp'), None)
    (out / 'injection_check.json').write_text(json.dumps(probe, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({'mode': args.mode, 'status': probe.get('status', probe.get('disturbance', {}).get('status')),
                      'result': str(out / 'injection_check.json')}, ensure_ascii=False), flush=True)
    return code


if __name__ == '__main__':
    sys.exit(main())
