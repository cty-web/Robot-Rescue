"""Interactive RGB-only high-level control of the adjust_bottle skills.

Each JSON line proposes one sequence; only the first action is executed. Any
remaining proposals are recorded but discarded pending a new visual decision.
The robot and physics remain paused while waiting for the next JSON line.
"""
import argparse
import json
import random
import subprocess
import sys
import time
import traceback
from copy import deepcopy
from pathlib import Path

from skills import RecoveryFailure, SkillExecutor, SkillExecutionError, validate_actions
from rolling_recovery import RollingRecoveryGate
from frame_evidence import select_frames, render_evidence, wait_samples

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gripper_release import GripperRelease, add_release_argument, load_release
from observation_policy import (METHODS, PeriodicRGB, SAMPLE_EVERY, model_frames, confirmed_failure, continuous_monitoring,
                                validate_observation, VisualFailure)
ROBOTWIN = ROOT / 'RoboTwin'
sys.path.insert(0, str(ROBOTWIN))


class BudgetExceeded(Exception):
    pass


def evaluate_task(task):
    """Read the task's independent score; never return it as an observation."""
    try:
        return {'task_success': bool(task.check_success())}
    except Exception as exc:
        return {'task_success': None, 'error_type': type(exc).__name__}


def final_action_judgment(event, visual_observation):
    """Apply the final-action rule to an explicit RGB observer report.

    This function does not inspect images or simulator state. The observer must
    examine the recorded frames and explicitly report visible failure evidence.
    A failed executor call always fails regardless of the observer's report.
    """
    if event is None or event.get('action', {}).get('skill') != 'adjust_to_target':
        if visual_observation is not None:
            raise ValueError('final_visual_observation only follows adjust_to_target')
        return None
    if visual_observation is not None:
        if (not isinstance(visual_observation, dict)
                or set(visual_observation) != {'obvious_failure', 'evidence'}
                or not isinstance(visual_observation['obvious_failure'], bool)
                or not isinstance(visual_observation['evidence'], str)
                or not visual_observation['evidence'].strip()):
            raise ValueError('final_visual_observation requires boolean obvious_failure and nonempty evidence')
    if not event.get('returned'):
        return {'status': 'failed', 'reason': 'skill_execution_failed',
                'visual_observation': visual_observation}
    if visual_observation is None:
        raise ValueError('inspect the final-action RGB frames and provide final_visual_observation')
    failed = visual_observation['obvious_failure']
    return {'status': 'failed' if failed else 'success',
            'reason': 'obvious_visual_failure' if failed else 'no_obvious_visual_failure',
            'visual_observation': visual_observation}


def apply_final_command_rule(command, events):
    """Apply the latest final-task judgment across subsequent observation actions."""
    last_final = next((event for event in reversed(events)
                       if event.get('action', {}).get('skill') == 'adjust_to_target'), None)
    prior_judgment = last_final.get('final_visual_judgment') if last_final else None
    pending = None if prior_judgment is not None else last_final
    new_judgment = final_action_judgment(pending, command.get('final_visual_observation'))
    effective_judgment = new_judgment if new_judgment is not None else prior_judgment
    if command.get('done'):
        if effective_judgment is not None:
            command['status'] = effective_judgment['status']
        elif command.get('status') == 'success':
            raise ValueError('cannot claim success before a final task action is judged')
        elif command.get('status') not in ('failed', 'uncertain'):
            command['status'] = 'uncertain'
    return last_final, new_judgment


def decode_command(line):
    obj = json.loads(line)
    if not isinstance(obj, dict):
        raise ValueError('expected a JSON object')
    if obj.get('status', 'running') not in ('running', 'recover', 'success', 'failed', 'uncertain'):
        raise ValueError('invalid status')
    if not isinstance(obj.get('evidence', ''), str):
        raise ValueError('evidence must be text')
    if obj.get('done') is True:
        if set(obj) - {'done', 'status', 'evidence', 'final_visual_observation', 'rolling_observation'}:
            raise ValueError('invalid done fields')
        return obj
    if set(obj) - {'arm', 'status', 'evidence', 'actions', 'final_visual_observation',
                   'start_rolling_recovery', 'rolling_observation', 'test_disturbance'}:
        raise ValueError('unknown command fields')
    if 'start_rolling_recovery' in obj and obj['start_rolling_recovery'] is not True:
        raise ValueError('start_rolling_recovery must be true')
    if 'test_disturbance' in obj and obj['test_disturbance'] != 'open_after_lift':
        raise ValueError('unknown test disturbance')
    if obj.get('arm') not in ('left', 'right'):
        raise ValueError('arm must be left or right')
    actions = validate_actions(obj.get('actions'))
    if not actions:
        raise ValueError('actions must not be empty')
    obj['actions'] = actions
    return obj


def after_recovery_skill(event, gate):
    """Once the fingers release the bottle it can roll, even if retreat fails."""
    if event['action']['skill'] in ('rotate_hook', 'pivot_bottle', 'single_finger_hook', 'dual_finger_hook'):
        if event['returned'] or event.get('end_step', 0) > event.get('start_step', 0):
            gate.start()
            event['rolling_wait_required'] = True
    elif (event['action']['skill'] == 'retreat_gripper'
            and event.get('failure_reason') != 'table_support_required'):
        gate.start()
        event['rolling_wait_required'] = True


def comparison_observation(observation, folder, selected, method):
    """Expose only the requested individual images. Keep the montage for review."""
    candidates = [str(folder / f['path']) for f in selected]
    if 'marked_final' in observation and not observation.get('periodic'):
        candidates[-1] = observation['marked_final']
    visible = model_frames(candidates, method)
    validate_observation(method, observation['type'], visible)
    public = {k:v for k,v in observation.items() if k not in ('montage','marked_final','frame_steps')}
    return dict(public, input_frames=visible)


def main():
    parser = argparse.ArgumentParser()
    add_release_argument(parser)
    parser.add_argument('--boundary-only', action='store_true')
    parser.add_argument('--method', choices=METHODS, help='B2/M 模型对照，省略时保留人工拼图协议')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sample-every', type=int)
    parser.add_argument('--max-steps', type=int, default=20000)
    parser.add_argument('--max-actions', type=int, default=30)
    parser.add_argument('--roll-after-drop', action='store_true',
                        help='development only: give the released bottle one small horizontal/angular velocity disturbance')
    parser.add_argument('--roll-speed', type=float, default=0.12,
                        help='development disturbance: speed delta in m/s along world -Y')
    parser.add_argument('--roll-spin', type=float, default=3.0,
                        help='development disturbance: angular-speed delta in rad/s about world X')
    args = parser.parse_args()
    if args.sample_every is None:
        args.sample_every = SAMPLE_EVERY if args.method else 50
    clock = PeriodicRGB(args.sample_every)
    config = load_release(args.release_config)
    release = GripperRelease(config, args.seed) if config else None
    if min(args.sample_every, args.max_steps, args.max_actions) < 1:
        parser.error('limits must be positive')
    if not 0 <= args.roll_speed <= 0.2 or not 0 <= args.roll_spin <= 5:
        parser.error('roll speed must be 0–0.2 m/s and spin 0–5 rad/s')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    frames = out / 'frames'
    frames.mkdir()
    continuous = continuous_monitoring(args.method, args.boundary_only)
    record = {'seed': args.seed, 'method': args.method, 'continuous': continuous, 'task': 'adjust_bottle', 'mode': 'interactive_rgb_only',
              'max_steps': args.max_steps, 'max_actions': args.max_actions,
              'sample_every': args.sample_every, 'check_every': clock.period if continuous else None, 'roll_after_drop': args.roll_after_drop,
              'actions': [], 'decisions': []}
    if release:
        record['gripper_release'] = release.report
    started = time.monotonic()
    task = scene = writer = None
    evaluation_checkpoints = []
    rolling_gate = RollingRecoveryGate()
    status = 'error'
    try:
        import cv2
        import imageio_ffmpeg
        from PIL import Image, ImageDraw
        import yaml
        from envs.adjust_bottle import adjust_bottle
        from envs.utils import ArmTag

        cfg = yaml.safe_load((ROBOTWIN / 'env_cfg/task_config/demo_clean.yml').read_text())
        robot_dir = ROBOTWIN / 'assets/embodiments/aloha-agilex'
        robot_cfg = yaml.safe_load((robot_dir / 'config.yml').read_text())
        cfg.update(task_name='adjust_bottle', task_config='interactive_bottle',
                   left_robot_file=str(robot_dir), right_robot_file=str(robot_dir),
                   left_embodiment_config=robot_cfg, right_embodiment_config=robot_cfg,
                   dual_arm_embodied=True, render_freq=0, collect_data=False,
                   save_data=False, need_plan=True, save_path=str(out))
        random.seed(args.seed)
        task = adjust_bottle()
        task.setup_demo(now_ep_num=0, seed=args.seed, **cfg)

        class RecordingScene:
            def __init__(self, original):
                self.original, self.steps, self.index = original, 0, 0
                self.samples, self.current = [], None
                self.extra_steps = set()
            def __getattr__(self, name):
                return getattr(self.original, name)
            def rgb(self):
                task._update_render()
                task.cameras.update_picture()
                return task.cameras.get_rgb()['head_camera']['rgb']
            def capture(self, kind, rgb=None):
                rgb = self.rgb() if rgb is None else rgb
                self.index += 1
                rel = f'frames/{self.index:05d}_step{self.steps:06d}_{kind}.png'
                Image.fromarray(rgb).save(out / rel)
                item = {'path': rel, 'step': self.steps, 'kind': kind}
                self.samples.append(item)
                return item
            def step(self):
                nonlocal writer
                if continuous and self.current and clock.due(self.steps):
                    check_progress(clock.take(self.steps))
                if self.steps >= args.max_steps:
                    raise BudgetExceeded('physics_budget_exhausted')
                if release:
                    release.step(self.steps, self.original.step)
                else:
                    self.original.step()
                self.steps += 1
                sample = self.steps % args.sample_every == 0 or self.steps in self.extra_steps
                video = self.steps % 25 == 0
                if sample or video:
                    rgb = self.rgb()
                    if continuous and self.steps % args.sample_every == 0:
                        clock.add(self.steps, self.capture('periodic', rgb))
                    elif sample and self.current:
                        self.capture('during', rgb)
                    if video:
                        if writer is None:
                            h, w = rgb.shape[:2]
                            writer = cv2.VideoWriter(str(out / 'episode_raw.mp4'),
                                cv2.VideoWriter_fourcc(*'mp4v'), 10.0, (w, h))
                            if not writer.isOpened():
                                raise RuntimeError('video writer unavailable')
                        writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

        scene = RecordingScene(task.scene)
        task.scene = scene
        initial = [scene.capture('initial')]
        for _ in range(3):
            for _ in range(args.sample_every):
                scene.step()
            initial.append(scene.samples[-1] if continuous else scene.capture('initial'))
        with Image.open(out / initial[0]['path']) as first_image:
            w, h = first_image.size
        sheet = Image.new('RGB', (w * 2, (h + 25) * 2), 'white')
        draw = ImageDraw.Draw(sheet)
        for i, item in enumerate(initial):
            x, y = (i % 2)*w, (i // 2)*(h+25)
            with Image.open(out / item['path']) as img:
                sheet.paste(img.convert('RGB'), (x, y+25))
            draw.text((x+4, y+5), f'initial step {item["step"]}', fill='black')
        sheet.save(out / 'initial_multiframe.png')
        record['initial_frames'] = initial
        observation = {'type': 'initial_observation', 'montage': str(out / 'initial_multiframe.png'),
                       'physics_step': scene.steps}
        if args.method == 'M' and not continuous:
            observation = comparison_observation(observation, out, initial, args.method)
            record['initial_input_frames'] = [Path(f).name for f in observation['input_frames']]
        if continuous or args.method == 'B2':
            record['initial_input_frames'] = []
        else:
            print('OBSERVATION ' + json.dumps(observation), flush=True)

        def check_progress(samples):
            info = dict(type='execution_check', periodic=True, arm=command['arm'], action=action,
                        start_step=event['start_step'], physics_step=scene.steps)
            obs = comparison_observation(info, out, samples, args.method)
            print('OBSERVATION ' + json.dumps(obs, ensure_ascii=False), flush=True)
            print('WAIT_FOR_JSON', flush=True)
            line = sys.stdin.readline()
            if not line:
                raise BudgetExceeded('input_closed')
            verdict = json.loads(line)
            interrupt = confirmed_failure(verdict)
            event.setdefault('checks', []).append(dict(step=scene.steps, decision=verdict,
                frames=[Path(f).name for f in obs['input_frames']], intervene=interrupt))
            if interrupt:
                raise VisualFailure(verdict)

        while True:
            if len(record['actions']) >= args.max_actions and not continuous and args.method != 'B2':
                status = 'action_budget_exhausted'
                break
            fixed_start = (continuous or args.method == 'B2') and not record['actions']
            if not fixed_start:
                print('WAIT_FOR_JSON', flush=True)
                line = sys.stdin.readline()
                if not line:
                    status = 'input_closed'
                    break
            try:
                if fixed_start:
                    # Use the task's baseline arm selection without sending an initial image.
                    command = dict(arm='right' if task.qpose_tag == 1 else 'left',
                                   actions=validate_actions([dict(skill='grasp', target='current_target',
                                                                  approach_angle_deg=90)]))
                else:
                    command = decode_command(line)
                final_event, judgment = apply_final_command_rule(command, record['actions'])
                last_event = record['actions'][-1] if record['actions'] else None
                if command.get('test_disturbance'):
                    if (not last_event or last_event['action']['skill'] != 'lift'
                            or not last_event['returned']
                            or command['actions'][0]['skill'] != 'open_gripper'
                            or command['arm'] != last_event['arm']):
                        raise ValueError('open_after_lift requires opening the lifting arm immediately after lift')
                next_gate = deepcopy(rolling_gate)
                if command.get('start_rolling_recovery'):
                    if not command.get('evidence', '').strip():
                        raise ValueError('starting rolling recovery requires visual evidence')
                    next_gate.start()
                next_gate.check(command, last_event)
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                if fixed_start:
                    raise
                print('INVALID_COMMAND ' + json.dumps({'error': str(exc)}, ensure_ascii=False), flush=True)
                continue
            rolling_gate = next_gate
            if command.get('start_rolling_recovery') or command.get('rolling_observation'):
                record.setdefault('rolling_recovery', []).append({
                    'physics_step': scene.steps, 'observation': command.get('rolling_observation'),
                    'start_evidence': command.get('evidence') if command.get('start_rolling_recovery') else None,
                    'gate': rolling_gate.snapshot()})
                print('ROLLING_RECOVERY ' + json.dumps(rolling_gate.snapshot(), ensure_ascii=False), flush=True)
            if judgment is not None:
                final_event['final_visual_judgment'] = judgment
                (out / 'progress.json').write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n')
                print('FINAL_VISUAL_JUDGMENT ' + json.dumps(judgment, ensure_ascii=False), flush=True)
            record['decisions'].append(command)
            if command.get('done'):
                status = 'high_level_done'
                break
            if len(record['actions']) >= args.max_actions:
                status = 'action_budget_exhausted'
                break
            action, arm = command['actions'][0], ArmTag(command['arm'])
            event = {'index': len(record['actions']) + 1, 'action': action,
                     'arm': command['arm'], 'discarded_after_first': command['actions'][1:],
                     'start_step': scene.steps}
            if command.get('test_disturbance'):
                event['test_disturbance'] = command['test_disturbance']
            scene.samples, scene.current = [], action['skill']
            scene.extra_steps = (wait_samples(scene.steps, action.get('steps', 125))
                                 if action['skill'] == 'wait' else set())
            scene.capture('before')
            error = None
            if release:
                release.begin(task, action['skill'], scene.steps)
            try:
                executor = SkillExecutor(task, arm, interrupt_exceptions=(BudgetExceeded, VisualFailure))
                executor.execute(action)
                event['returned'] = True
            except VisualFailure as failure:
                for side in ('left', 'right'):
                    q = getattr(task.robot, f'get_{side}_arm_real_jointState')()[:-1]
                    task.robot.set_arm_joints(q, [0.] * len(q), side)
                error = 'visual_failure'
                event.update(returned=False, failure_stage=action['skill'],
                             failure_reason='dropped' if failure.dropped else error)
            except BudgetExceeded as exc:
                error = str(exc)
                event['returned'] = False
            except RecoveryFailure as exc:
                error = 'skill_execution_failed'
                event.update(returned=False, failure_stage=exc.stage, failure_reason=exc.reason)
            except SkillExecutionError:
                error = 'skill_execution_failed'
                event['returned'] = False
            finally:
                if release:
                    release.end(scene.steps)
            if args.roll_after_drop and command.get('test_disturbance') == 'open_after_lift' and event['returned']:
                # Developer-injected disturbance, not a high-level observation.
                # Change velocities once; do not reset, teleport or move the bottle afterwards.
                import sapien
                body = task.bottle.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
                if body is None:
                    raise RuntimeError('bottle dynamic body unavailable for roll disturbance')
                linear = [float(v) for v in body.get_linear_velocity()]
                angular = [float(v) for v in body.get_angular_velocity()]
                body.set_linear_velocity([linear[0], linear[1] - args.roll_speed, linear[2]])
                body.set_angular_velocity([angular[0] + args.roll_spin, angular[1], angular[2]])
                event['roll_disturbance'] = {'kind': 'one_time_velocity_delta',
                    'linear_delta_m_s': [0.0, -args.roll_speed, 0.0],
                    'angular_delta_rad_s': [args.roll_spin, 0.0, 0.0],
                    'physics_step': scene.steps}
            event['end_step'] = scene.steps
            if action['skill'] == 'adjust_to_target' and event['returned']:
                # Development-only independent score before any observation
                # movement. Kept in memory, written only after the episode;
                # it does not enter observations or high-level decisions.
                evaluation_checkpoints.append({
                    'after_action_index': event['index'],
                    'after_skill': 'adjust_to_target',
                    'physics_step': scene.steps,
                    **evaluate_task(task),
                })
            final = scene.capture('after')
            event['frames'] = list(scene.samples)
            event['error'] = error
            marked_rel = f'action_{event["index"]:02d}_marked.png'
            sheet_rel = f'action_{event["index"]:02d}_multiframe.png'
            selected = select_frames(scene.samples)
            render_evidence(out, selected, action['skill'], event['returned'],
                            out / marked_rel, out / sheet_rel)
            event.update(marked_final=marked_rel, montage=sheet_rel, montage_frames=selected)
            if action['skill'] == 'adjust_to_target' and not event['returned']:
                # An executor failure cannot become a visual success, including
                # when the physics budget stops the episode immediately.
                event['final_visual_judgment'] = final_action_judgment(event, None)
            after_recovery_skill(event, rolling_gate)
            if event.get('failure_reason') == 'dropped' and not rolling_gate.active:
                rolling_gate.start()
                event['rolling_wait_required'] = True
            record['actions'].append(event)
            (out / 'progress.json').write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n')
            observation = {'type': 'skill_failed' if error else 'skill_completed',
                  'action': action, 'returned': event['returned'], 'error': error,
                  'montage': str(out / sheet_rel), 'marked_final': str(out / marked_rel),
                  'start_step': event['start_step'], 'end_step': event['end_step'],
                  'frame_steps': [f['step'] for f in selected]}
            for key in ('failure_stage', 'failure_reason', 'rolling_wait_required'):
                if key in event:
                    observation[key] = event[key]
            if rolling_gate.active:
                observation['rolling_gate'] = rolling_gate.snapshot()
            if action['skill'] == 'adjust_to_target':
                observation['final_action_rule'] = ('Examine RGB; in the next command supply '
                    'final_visual_observation with obvious_failure boolean and evidence. '
                    'Normal return plus no obvious failure means success; errors mean failure.')
            if error in ('physics_budget_exhausted','input_closed'):
                status = error
                break
            if args.method:
                observation['arm'] = command['arm']
                window = selected
                if continuous:
                    # Bottle commands require a new decision after each action.
                    # Stop the drive override and hold until the next global tick.
                    scene.current = None
                    scene.extra_steps.clear()
                    while not clock.due(scene.steps):
                        scene.step()
                    window = clock.take(scene.steps)
                    observation.update(periodic=True, physics_step=scene.steps)
                    event['decision_step'] = scene.steps
                observation = comparison_observation(observation, out, window, args.method)
                event['input_frames'] = [Path(f).name for f in observation['input_frames']]
            print('OBSERVATION ' + json.dumps(observation, ensure_ascii=False), flush=True)
            scene.current = None
            if error:
                # Only reset the planner bookkeeping after a failed request, not
                # scene state; subsequent commands must be explicitly proposed.
                task.plan_success = True
    except BudgetExceeded as exc:
        status = str(exc)
    except Exception as exc:
        status = 'initialization_or_runner_error'
        # Full details are evaluator/developer side, never forwarded as observation.
        (out / 'internal_error.txt').write_text(traceback.format_exc())
        record['error_type'] = type(exc).__name__
    finally:
        record['stop_reason'] = status
        record['elapsed_seconds_including_wait'] = round(time.monotonic() - started, 3)
        if scene is not None:
            record['physics_steps'] = scene.steps
            task.scene = scene.original
        if writer is not None:
            writer.release()
        evaluation = {'task_success': None, 'checkpoints': evaluation_checkpoints}
        if task is not None and scene is not None:
            evaluation.update(evaluate_task(task))
        (out / 'evaluator.json').write_text(json.dumps(evaluation, ensure_ascii=False, indent=2)+'\n')
        if task is not None and hasattr(task, 'scene'):
            try:
                task.close_env()
            except Exception as exc:
                record['close_error_type'] = type(exc).__name__
        raw = out / 'episode_raw.mp4'
        if raw.exists():
            try:
                subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-i', str(raw),
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                    str(out/'episode.mp4')], check=True, capture_output=True, timeout=120)
                record['video'] = 'episode.mp4'
                record['video_sampling'] = 'one frame per 25 physics steps; playback 10 fps; excludes waits'
            except Exception:
                record['video'] = 'episode_raw.mp4'
        (out/'result.json').write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n')
        print('RESULT ' + json.dumps({'seed': args.seed, 'stop_reason': status,
              'result': str(out/'result.json')}, ensure_ascii=False), flush=True)
    return 0 if status == 'high_level_done' else 1


if __name__ == '__main__':
    sys.exit(main())
