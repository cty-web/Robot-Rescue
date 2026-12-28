"""Seed-20 development: vertical search, physical relocation, then regrasp.

Manually triggered; privileged object checks are only development safeguards.
Each invocation is one episode and refuses to overwrite an existing result.
"""
import argparse
import json
import numpy as np

import record_seed20_natural_recovery as harness
from recovery_skills import (RecoveryUnavailable, grasp_horizontal_block,
                             wait_for_block_stability, restage_upright_then_handover,
                             _move_checked)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--attempt', type=int, choices=(1, 2, 3), required=True)
    args = parser.parse_args()
    out = harness.expert.ROOT / 'stage_validation' / 'seed20_relocate' / f'attempt_{args.attempt}'
    if out.exists():
        raise SystemExit('Episode directory exists; refusing to overwrite')
    harness.OUT = out
    harness.STOP_IF_RECOVERY_LIFT_FAILED = True
    diag = {'attempt': args.attempt, 'initial_vertical_candidates': [],
            'after_vertical_candidates': [], 'inclined_candidates': [],
            'wait_before': {}, 'wait_after': {}, 'movement': {}, 'bridge': [],
            'events': []}
    original_handover = harness.expert.handover

    def event(name):
        diag['events'].append(name)
        print(name, flush=True)

    def recover(task, name, arm):
        task.scene.label = '3A. OPEN AND WITHDRAW'
        _move_checked(task, task.open_gripper(arm))
        _move_checked(task, task.back_to_origin(arm))
        if args.attempt == 1:
            wait_for_block_stability(task, diagnostics=diag['wait_before'])
        else:
            diag['wait_before']['skipped'] = 'Try earlier grasp before the block rolls farther; release is still followed by stability wait.'
        task.scene.label = '3B. PLAN VERTICAL GRASP'
        event('preflight_vertical')
        try:
            grasp_horizontal_block(task, arm, grasp_mode='vertical_search',
                                   diagnostics=diag['initial_vertical_candidates'], plan_only=True,
                                   prepare_arm=args.attempt != 3)
        except RecoveryUnavailable as exc:
            if str(exc) != 'No feasible horizontal-block grasp candidate' or not task.plan_success:
                raise
            event('no_feasible_vertical_candidate')
        else:
            event('vertical_candidate_available_skip_relocation')
            grasp_horizontal_block(task, arm, grasp_mode='vertical_search',
                                   diagnostics=diag['after_vertical_candidates'])
            return

        task.scene.label = '3C. GRASP WITH AVAILABLE INCLINED APPROACH'
        event('grasp_for_relocation')
        grasp_horizontal_block(task, arm, grasp_mode='slow_inclined',
                               diagnostics=diag['inclined_candidates'], prepare_arm=args.attempt != 3)
        p0 = np.asarray(task.box.get_pose().p, dtype=float)
        diag['movement']['before_lift'] = p0.tolist()
        _move_checked(task, task.move_by_displacement(arm, z=0.10))
        p1 = np.asarray(task.box.get_pose().p, dtype=float)
        diag['movement']['after_lift'] = p1.tolist()
        diag['movement']['lift_delta_m'] = float(p1[2] - p0[2])
        if p1[2] - p0[2] < .05:
            raise RecoveryUnavailable('Relocation grasp did not lift block 5 cm')
        task.scene.label = '3D. CARRY BLOCK TOWARD WORKSPACE'
        event('carry_closer')
        _move_checked(task, task.move_by_displacement(arm, x=.10, y=-.10))
        p2 = np.asarray(task.box.get_pose().p, dtype=float)
        diag['movement']['after_carry'] = p2.tolist()
        diag['movement']['carry_delta_m'] = (p2 - p1).tolist()
        if p2[0] - p1[0] < .05 or p1[1] - p2[1] < .05 or p2[2] < p0[2] + .04:
            raise RecoveryUnavailable('Object did not remain held while moving closer')
        task.scene.label = '3E. LOWER AND RELEASE BLOCK'
        _move_checked(task, task.move_by_displacement(arm, z=-.09))
        p3 = np.asarray(task.box.get_pose().p, dtype=float)
        diag['movement']['before_release'] = p3.tolist()
        # Translation of the wrist down 9 cm should carry the object with it.
        # This is an executor-side guard, not a high-level observation.
        expected_release = p2 + np.array([0., 0., -.09])
        diag['movement']['release_tracking_error_m'] = float(np.linalg.norm(p3 - expected_release))
        if np.linalg.norm(p3 - expected_release) > .04:
            raise RecoveryUnavailable('Object did not track gripper during lowering')
        if p3[0] - p0[0] < .04 or p0[1] - p3[1] < .04:
            raise RecoveryUnavailable('Object did not arrive at nearer release location')
        _move_checked(task, task.open_gripper(arm))
        event('released')
        _move_checked(task, task.back_to_origin(arm))
        task.scene.label = '3F. WAIT FOR RELOCATED BLOCK TO SETTLE'
        wait_for_block_stability(task, diagnostics=diag['wait_after'])
        p4 = np.asarray(task.box.get_pose().p, dtype=float)
        diag['movement']['settled_position'] = p4.tolist()
        diag['movement']['settled_delta_m'] = (p4 - p0).tolist()
        if p4[0] - p0[0] < .04 or p0[1] - p4[1] < .04:
            raise RecoveryUnavailable('Released object did not settle closer')
        task.scene.label = '3G. REPLAN VERTICAL GRASP'
        event('vertical_grasp_after_relocation')
        grasp_horizontal_block(task, arm, grasp_mode='vertical_search',
                               diagnostics=diag['after_vertical_candidates'], slow_factor=3)
        event('vertical_grasp_returned')

    def bridge(task, arm, other):
        task.scene.label = '5. RESTAGE UPRIGHT AND HAND OVER'
        restage_upright_then_handover(task, arm, other, handover_fn=original_handover,
                                      diagnostics=diag['bridge'])

    harness.regrasp_after_miss = recover
    harness.expert.handover = bridge
    harness.HANDOVER_LABEL = '5. RESTAGE UPRIGHT AND HAND OVER'
    harness.main()
    path = out / 'result.json'
    data = json.loads(path.read_text())
    data['relocation_rule'] = diag
    data['caveat'] = ('Finite CuRobo candidate search is not proof of geometric unreachable; '
                      'carried object not modeled as attached collision geometry; '
                      'development only, true object state used for checks.')
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    return 0 if data.get('task_success') else 1


if __name__ == '__main__':
    raise SystemExit(main())
