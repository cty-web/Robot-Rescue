"""Development-only normal and disturbed handover-block pickup.

No model: requests are hand-written. Simulator state and scoring stay in the
separate evaluator record. Each episode is initialized once, then never reset.
The disturbance is a one-time linear velocity impulse, followed by settling.
"""
import json
import math
import time
import traceback
from pathlib import Path

import numpy as np
import sapien
from PIL import Image
import handover_stages as expert
import validate_recovery as validation
from simulation_worker import BudgetScene
from structured_skills import Executor

OUT = expert.ROOT / 'stage_validation' / 'structured_handover_minimal'
SEQUENCE = [
    {'skill': 'open_gripper'}, {'skill': 'return_to_start'},
    {'skill': 'move_to_pregrasp', 'target': 'current_target'},
    {'skill': 'move_to_grasp', 'target': 'current_target'},
    {'skill': 'close_gripper'}, {'skill': 'lift', 'target': 'current_target'},
]


def run(condition):
    out = OUT / condition
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    task = None
    diagnostic = {'task': 'handover_block', 'seed': 0, 'condition': condition,
                  'purpose': 'privileged development evaluation; never a high-level input',
                  'reset_during_episode': False, 'action_steps': []}
    feedback = {'sequence': SEQUENCE, 'source': 'manual', 'model_used': False}
    try:
        task = validation.setup('handover_block', 0, out)
        actor, arm = validation.get_actor_arm('handover_block', task)
        task.scene = BudgetScene(task.scene)
        task.scene.budget = 20000

        def position(): return [float(v) for v in actor.get_pose().p]
        def snapshot(name):
            rgb = task.get_obs()['observation']['head_camera']['rgb']
            Image.fromarray(rgb).save(out / (name + '.png'))
        snapshot('00_initial')
        diagnostic['initial_position_m'] = position()
        if condition == 'disturbed_recovery':
            validation.initial_grasp(task, 'handover_block', actor, arm, True)
            before = position()
            validation.lift(task, 'handover_block', arm)
            after = position()
            diagnostic['miss_lift_delta_z_m'] = after[2] - before[2]
            snapshot('01_after_miss')
            # Deliberate physical test perturbation; no environment reset or pose teleport.
            body = next(c for c in actor.actor.get_components()
                        if isinstance(c, sapien.physx.PhysxRigidDynamicComponent))
            diagnostic['before_impulse_position_m'] = position()
            body.set_linear_velocity([0.30, 0.0, 0.0])
            diagnostic['injected_velocity_m_s'] = [0.30, 0.0, 0.0]
            for _ in range(500): task.scene.step()
            diagnostic['settled_position_m'] = position()
            for _ in range(100): task.scene.step()
            diagnostic['after_stability_window_position_m'] = position()
            diagnostic['stability_window_drift_m'] = float(np.linalg.norm(
                np.array(position()) - np.array(diagnostic['settled_position_m'])))
            diagnostic['disturbance_distance_m'] = float(np.linalg.norm(
                np.array(position()) - np.array(diagnostic['before_impulse_position_m'])))
            snapshot('02_after_disturbance')
            if diagnostic['miss_lift_delta_z_m'] >= 0.05:
                raise RuntimeError('development condition did not produce a missed lift')
            if diagnostic['disturbance_distance_m'] < 0.005 or diagnostic['stability_window_drift_m'] > 0.002:
                raise RuntimeError('development perturbation was too small or did not settle')
        diagnostic['pre_sequence_position_m'] = position()
        before_lift = None
        def on_action(name, status):
            nonlocal before_lift
            entry = {'name': name, 'status': status, 'physics_step': task.scene.steps}
            diagnostic['action_steps'].append(entry)
            snapshot(f"03_action_{len(diagnostic['action_steps']):02d}_{name}")
            if name == 'close_gripper' and status == 'returned': before_lift = position()
        def on_error(name, exc):
            diagnostic['executor_error'] = {'action': name, 'error': f'{type(exc).__name__}: {exc}',
                                            'traceback': traceback.format_exc()}
        feedback['executor'] = Executor(task, arm).execute(
            SEQUENCE, on_action=on_action, on_error=on_error)
        diagnostic['after_sequence_position_m'] = position()
        if before_lift is not None:
            diagnostic['object_lift_delta_z_m'] = position()[2] - before_lift[2]
            diagnostic['object_lifted_5cm'] = diagnostic['object_lift_delta_z_m'] >= 0.05
        snapshot('04_final')
    except Exception as exc:
        diagnostic['error'] = f'{type(exc).__name__}: {exc}'
        diagnostic['traceback'] = traceback.format_exc()
    finally:
        diagnostic['elapsed_seconds'] = round(time.monotonic() - t0, 3)
        if task is not None:
            if isinstance(task.scene, BudgetScene):
                diagnostic['physics_steps'] = task.scene.steps
                task.scene = task.scene.scene
            task.close_env()
        (out / 'evaluator.json').write_text(json.dumps(diagnostic, indent=2, ensure_ascii=False) + '\n')
        (out / 'manual_request_feedback.json').write_text(json.dumps(feedback, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(diagnostic, indent=2, ensure_ascii=False), flush=True)
    return bool(diagnostic.get('object_lifted_5cm') and feedback.get('executor', {}).get('status') == 'returned')


def main():
    results = [run('normal'), run('disturbed_recovery')]
    return 0 if all(results) else 1

if __name__ == '__main__':
    raise SystemExit(main())
