"""One seed-20 episode: vertical search; if unavailable, one pull; search again."""
import json

import record_seed20_natural_recovery as harness
from recovery_skills import (RecoveryUnavailable, grasp_horizontal_block,
                             pull_block_with_open_jaws, wait_for_block_stability,
                             rotate_held_block_upright, present_upright_block_to_right)


def main():
    out = harness.expert.ROOT / 'stage_validation' / 'single_finger_pull_seed20'
    if out.exists():
        raise SystemExit('Trial directory exists; refusing to repeat or overwrite')
    harness.OUT = out
    harness.STOP_IF_RECOVERY_LIFT_FAILED = True
    wait_before, wait_after, before, after, pull, motion, rotate, transition = {}, {}, [], [], {}, {}, {}, {}
    checkpoints = []
    original_handover = harness.expert.handover

    def mark(name, status):
        checkpoints.append({'step': name, 'status': status})
        print(f'{name}: {status}', flush=True)

    def recover(task, name, arm):
        task.scene.label = '3A. WAIT FOR BLOCK STABILITY'
        mark('wait_before_pull', 'started')
        wait_for_block_stability(task, diagnostics=wait_before)
        mark('wait_before_pull', 'completed')
        task.scene.label = '3B. SEARCH VERTICAL GRASP'
        mark('initial_vertical_search', 'started')
        try:
            grasp_horizontal_block(task, arm, grasp_mode='vertical_search', diagnostics=before,
                                   slow_factor=3, motion_diagnostics=motion)
        except RecoveryUnavailable as exc:
            if str(exc) != 'No feasible horizontal-block grasp candidate' or not task.plan_success:
                raise
            mark('initial_vertical_search', 'no_feasible_candidate')
        else:
            mark('initial_vertical_search', 'grasp_returned')
            return
        task.scene.label = '3C. ONE OPEN FINGER - HOOK AND PULL'
        mark('one_physical_pull', 'started')
        pull_block_with_open_jaws(task, arm, diagnostics=pull, one_finger=True)
        mark('one_physical_pull', 'completed')
        task.scene.label = '3D. WAIT AFTER PULL'
        mark('wait_after_pull', 'started')
        wait_for_block_stability(task, diagnostics=wait_after)
        mark('wait_after_pull', 'completed')
        task.scene.label = '3E. REPLAN VERTICAL GRASP'
        mark('second_vertical_search', 'started')
        grasp_horizontal_block(task, arm, grasp_mode='vertical_search', diagnostics=after,
                               slow_factor=3, motion_diagnostics=motion)
        mark('second_vertical_search', 'grasp_returned')

    def continue_handover(task, arm, other):
        task.scene.label = '5A. ROTATE UPRIGHT'
        mark('rotate_upright', 'started')
        rotate_held_block_upright(task, arm, diagnostics=rotate)
        mark('rotate_upright', 'completed')
        task.scene.label = '5B. PRESENT TO RIGHT ARM'
        mark('present_to_right', 'started')
        present_upright_block_to_right(task, arm, diagnostics=transition)
        mark('present_to_right', 'completed')
        task.scene.label = '5C. ORIGINAL HANDOVER'
        mark('original_handover', 'started')
        original_handover(task, arm, other)
        mark('original_handover', 'completed')

    harness.regrasp_after_miss = recover
    harness.expert.handover = continue_handover
    harness.HANDOVER_LABEL = '5A. ROTATE UPRIGHT'
    status = harness.main()
    path = out / 'result.json'
    data = json.loads(path.read_text())
    data.update(strategy='vertical search; if unavailable, one open-jaw single-finger edge pull closer; settle and replan vertically',
                wait_before=wait_before, wait_after=wait_after, vertical_candidates_before=before,
                vertical_candidates_after=after, pull_diagnostics=pull, grasp_motion=motion,
                rotation_diagnostics=rotate, transition_diagnostics=transition,
                checkpoints=checkpoints, trial_count=1,
                note='Manual development trigger; privileged diagnostics stay on executor/evaluator side.')
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    return 0 if status == 0 and data.get('task_success') is True else 1


if __name__ == '__main__':
    raise SystemExit(main())
