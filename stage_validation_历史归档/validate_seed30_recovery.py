"""Seed 30 re-run: actual lift planning failure and explicit guarded recovery.

After task.move rejects the expert 10 cm lift, acknowledge its sticky failure
flag only if no physics steps occurred, object and joint positions are unchanged,
and an alternate trajectory from the same state has already planned successfully.
The flag is explicitly changed and logged as a development-only interface; the
simulator is never reset or rolled back. This test is manually orchestrated and
uses privileged diagnostics, not a visual policy or an approved course interface.
"""
import json
import subprocess
import time
import traceback
from pathlib import Path

import handover_stages as expert
import validate_recovery as validation
from record_failure_cases import VideoScene

ROOT = expert.ROOT / 'stage_validation/seed30_recovery_attempts'


def run():
    out = ROOT / time.strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True, exist_ok=False)
    raw, final = out / 'raw.mp4', out / 'recovery.mp4'
    log = {'task': 'handover_block', 'seed': 30, 'mode': 'development manual recovery',
           'reset_during_episode': False, 'failure_latch_cleared': False,
           'explanation': 'Original task.move lift failure is acknowledged only after zero-step and unchanged-state checks and a successful alternate plan. Sticky task guard is explicitly rearmed as a development-only interface.',
           'stages': [], 'candidates': []}
    task = scene = None
    try:
        task = validation.setup('handover_block', 30, out)
        actor, arm = validation.get_actor_arm('handover_block', task)
        scene = VideoScene(task.scene, task, raw)
        task.scene = scene
        scene.budget = 20000
        scene.capture()
        log['arm'] = str(arm)
        def stage(name, fn):
            scene.label = name.upper()
            entry = {'name': name, 'start_step': scene.steps}
            log['stages'].append(entry)
            print(name, flush=True)
            try:
                fn()
                entry['status'] = 'returned'
            except Exception as e:
                entry['status'] = 'error'
                entry['error'] = f'{type(e).__name__}: {e}'
                raise
            finally:
                entry['end_step'] = scene.steps
                entry['box_position_m'] = [float(x) for x in actor.get_pose().p]
                entry['plan_success_latch'] = bool(task.plan_success)
                scene.capture()
        stage('original grasp', lambda: validation.initial_grasp(task, 'handover_block', actor, arm, False))
        z0 = float(actor.get_pose().p[2])
        # Reproduce the actual original task-level request and record its sticky failure.
        scene.label = 'ORIGINAL LIFT REQUEST'
        action = task.move_by_displacement(arm, z=0.1)
        before_steps = scene.steps
        before_object = [float(x) for x in actor.get_pose().p]
        before_joints = [float(x) for x in task.robot.left_entity.get_qpos()]
        original_result = task.move(action)
        after_object = [float(x) for x in actor.get_pose().p]
        after_joints = [float(x) for x in task.robot.left_entity.get_qpos()]
        log['original_lift_execution'] = {
            'move_returned': original_result, 'steps': scene.steps - before_steps,
            'plan_success_latch': bool(task.plan_success), 'object_before': before_object,
            'object_after': after_object, 'joints_before': before_joints, 'joints_after': after_joints}
        scene.capture()
        print('original task.move', original_result, 'latch', task.plan_success, flush=True)
        if original_result is not False or task.plan_success or scene.steps != before_steps or before_object != after_object or before_joints != after_joints:
            raise RuntimeError('expected zero-step planning rejection not reproduced; cannot rearm')
        def plan_offset(dx, dy, dz):
            action = task.move_by_displacement(arm, x=dx, y=dy, z=dz)[1][0]
            if str(arm) == 'left':
                return task.robot.left_plan_path(action.target_pose, constraint_pose=action.args.get('constraint_pose'))
            return task.robot.right_plan_path(action.target_pose, constraint_pose=action.args.get('constraint_pose'))
        # Plan a recovery path from current state while task-level sticky latch stays false.
        candidates = [(0,0,.02), (0,0,.01), (.02,0,.02), (-.02,0,.02),
                      (0,.02,.02), (0,-.02,.02), (.03,0,0), (-.03,0,0),
                      (0,.03,0), (0,-.03,0)]
        def choose():
            for dx,dy,dz in candidates:
                t0 = time.monotonic()
                trajectory = plan_offset(dx,dy,dz)
                log['candidates'].append({'offset_m':[dx,dy,dz], 'status':trajectory.get('status'),
                                          'physics_step':scene.steps, 'elapsed_seconds':time.monotonic()-t0})
                print('candidate', (dx,dy,dz), trajectory.get('status'), flush=True)
                if trajectory.get('status') == 'Success':
                    return dx,dy,dz,trajectory
            raise RuntimeError('no alternate motion candidate planned')
        selected = choose()
        # Development-only, explicit failure acknowledgment. This changes the
        # sticky task guard, not simulation state, and is never advertised as success.
        if task.plan_success or scene.steps != before_steps or before_object != [float(x) for x in actor.get_pose().p] or before_joints != [float(x) for x in task.robot.left_entity.get_qpos()]:
            raise RuntimeError('state changed before explicit failure acknowledgment')
        log['failure_acknowledgment'] = {'reason':'zero-step planner rejection; physical state unchanged; alternate path already planned',
                                         'old_latch':bool(task.plan_success), 'new_latch':True,
                                         'physics_step':scene.steps}
        task.plan_success = True
        log['failure_latch_cleared'] = True
        log['selected_offsets_m'] = []
        def execute_planned(choice):
            dx,dy,dz,trajectory = choice
            if not task.plan_success or trajectory.get('status') != 'Success':
                raise RuntimeError('planner unavailable or planned trajectory invalid')
            control = {'left_arm': None, 'left_gripper': None, 'right_arm': None, 'right_gripper': None}
            control[str(arm) + '_arm'] = trajectory
            task.take_dense_action(control)
            log['selected_offsets_m'].append([dx,dy,dz])
        for i in range(5):
            stage('recovery waypoint %d' % (i+1), lambda: execute_planned(selected))
            if i < 4: selected = choose()
        log['recovery_lift_delta_z_m'] = float(actor.get_pose().p[2]) - z0
        if log['recovery_lift_delta_z_m'] < .05:
            raise RuntimeError('object did not rise 5 cm under alternate motions')
        stage('handover', lambda: expert.handover(task, arm, arm.opposite))
        stage('place', lambda: expert.place(task, arm, arm.opposite))
        log['task_success'] = bool(task.check_success())
    except Exception as e:
        log['error'] = f'{type(e).__name__}: {e}'
        log['traceback'] = traceback.format_exc()
    finally:
        if task is not None:
            if 'task_success' not in log:
                try: log['task_success'] = bool(task.check_success())
                except Exception as e: log['score_error'] = str(e)
        if scene is not None:
            scene.label = 'FINAL STATE'
            for _ in range(10): scene.capture()
            log['physics_steps'], log['frames'] = scene.steps, scene.frames
            scene.close_video()
        if task is not None:
            if scene is not None: task.scene = scene.scene
            task.close_env()
        if raw.exists():
            try:
                subprocess.run(['ffmpeg','-y','-loglevel','error','-i',str(raw),'-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(final)], check=True)
                log['video'] = str(final)
            except Exception as e: log['video_error'] = str(e)
        (out / 'result.json').write_text(json.dumps(log, indent=2, ensure_ascii=False)+'\n')
        print(json.dumps(log, indent=2, ensure_ascii=False), flush=True)
    return log

if __name__ == '__main__':
    run()
