"""Exactly one seed-20 trial: settle, grasp, rotate, present, original task."""
import json

import record_seed20_natural_recovery as harness
from recovery_skills import (grasp_horizontal_block, rotate_held_block_upright,
                             wait_for_block_stability, present_upright_block_to_right)


def main():
    out = harness.expert.ROOT / 'stage_validation' / 'settle_present_seed20'
    if out.exists():
        raise SystemExit('Trial directory already exists; refusing another run or overwrite')
    harness.OUT = out
    harness.STOP_IF_RECOVERY_LIFT_FAILED = True
    wait_diagnostics, grasp_diagnostics = {}, []
    rotation_diagnostics, transition_diagnostics = {}, {}
    checkpoints = []
    original_handover = harness.expert.handover

    def checkpoint(name, status):
        checkpoints.append({'step': name, 'status': status})
        print(f'{name}: {status}', flush=True)

    def recover(task, name, arm):
        task.scene.label = '3A. WAIT FOR BLOCK TO SETTLE'
        checkpoint('wait_for_stability', 'started')
        wait_for_block_stability(task, diagnostics=wait_diagnostics)
        checkpoint('wait_for_stability', 'completed')
        task.scene.label = '3B. GRASP SETTLED HORIZONTAL BLOCK'
        checkpoint('horizontal_grasp', 'started')
        grasp_horizontal_block(task, arm, diagnostics=grasp_diagnostics)
        checkpoint('horizontal_grasp', 'returned')

    def rotate_present_handover(task, arm, other):
        task.scene.label = '5A. ROTATE UPRIGHT - HOLD GRIP'
        checkpoint('rotate_upright', 'started')
        rotate_held_block_upright(task, arm, diagnostics=rotation_diagnostics)
        checkpoint('rotate_upright', 'completed')
        task.scene.label = '5B. PRESENT BLOCK TO RIGHT ARM'
        checkpoint('transition_to_handover', 'started')
        present_upright_block_to_right(task, arm, diagnostics=transition_diagnostics)
        checkpoint('transition_to_handover', 'completed')
        task.scene.label = '5C. ORIGINAL HANDOVER'
        checkpoint('original_handover', 'started')
        original_handover(task, arm, other)
        checkpoint('original_handover', 'completed')

    harness.regrasp_after_miss = recover
    harness.expert.handover = rotate_present_handover
    harness.HANDOVER_LABEL = '5A. ROTATE UPRIGHT - HOLD GRIP'
    status = harness.main()
    path = out / 'result.json'
    data = json.loads(path.read_text())
    data.update(strategy='wait for stability; horizontal grasp; air rotation; present right; original handover and place',
                wait_diagnostics=wait_diagnostics, grasp_diagnostics=grasp_diagnostics,
                rotation_diagnostics=rotation_diagnostics, transition_diagnostics=transition_diagnostics,
                checkpoints=checkpoints, trials=1,
                stability_privileged_executor_state=True,
                note='Manually triggered development trial; not a high-level visual decision or formal B1.')
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    return 0 if status == 0 and data.get('task_success') is True else 1


if __name__ == '__main__':
    raise SystemExit(main())
