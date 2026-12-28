"""One independent seed-20 episode per chosen grasp mode; retain all outcomes."""
import argparse
import json

import record_seed20_natural_recovery as harness
from recovery_skills import (grasp_horizontal_block, rotate_held_block_upright,
                             wait_for_block_stability, present_upright_block_to_right)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['vertical_search', 'slow_inclined'], required=True)
    args = parser.parse_args()
    out = harness.expert.ROOT / 'stage_validation' / 'grasp_improvements_seed20' / args.mode
    if out.exists():
        raise SystemExit('Output already exists: refusing to overwrite or rerun this trial')
    harness.OUT = out
    harness.STOP_IF_RECOVERY_LIFT_FAILED = True
    wait, candidates, motion, rotation, transition, checkpoints = {}, [], {}, {}, {}, []
    original_handover = harness.expert.handover

    def mark(name, status):
        checkpoints.append({'step': name, 'status': status})
        print(f'{args.mode}: {name}: {status}', flush=True)

    def recover(task, name, arm):
        task.scene.label = '3A. WAIT FOR BLOCK TO SETTLE'
        mark('wait_for_stability', 'started')
        wait_for_block_stability(task, diagnostics=wait)
        mark('wait_for_stability', 'completed')
        task.scene.label = '3B. VERTICAL SEARCH' if args.mode == 'vertical_search' else '3B. SLOW INCLINED GRASP'
        mark('grasp', 'started')
        grasp_horizontal_block(task, arm, grasp_mode=args.mode,
                               slow_factor=3 if args.mode == 'slow_inclined' else 1,
                               diagnostics=candidates, motion_diagnostics=motion)
        mark('grasp', 'returned')

    def rotate_present_handover(task, arm, other):
        task.scene.label = '5A. ROTATE UPRIGHT - HOLD GRIP'
        mark('rotate_upright', 'started')
        rotate_held_block_upright(task, arm, diagnostics=rotation)
        mark('rotate_upright', 'completed')
        task.scene.label = '5B. PRESENT BLOCK TO RIGHT ARM'
        mark('transition_to_handover', 'started')
        present_upright_block_to_right(task, arm, diagnostics=transition)
        mark('transition_to_handover', 'completed')
        task.scene.label = '5C. ORIGINAL HANDOVER'
        mark('original_handover', 'started')
        original_handover(task, arm, other)
        mark('original_handover', 'completed')

    harness.regrasp_after_miss = recover
    harness.expert.handover = rotate_present_handover
    harness.HANDOVER_LABEL = '5A. ROTATE UPRIGHT - HOLD GRIP'
    status = harness.main()
    path = out / 'result.json'
    data = json.loads(path.read_text())
    data.update(mode=args.mode, wait_diagnostics=wait, grasp_diagnostics=candidates,
                motion_diagnostics=motion, rotation_diagnostics=rotation,
                transition_diagnostics=transition, checkpoints=checkpoints,
                trial_count=1, note='Manually scheduled development episode; diagnostic truth is executor/evaluator only.')
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    return 0 if status == 0 and data.get('task_success') is True else 1


if __name__ == '__main__':
    raise SystemExit(main())
