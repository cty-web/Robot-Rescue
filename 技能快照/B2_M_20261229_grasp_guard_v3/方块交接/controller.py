"""RoboTwin controller with global periodic RGB and optional legacy boundaries."""
import json
import math
import os
import random
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from gripper_release import GripperRelease, ReleaseConfig
from block_disturbance import BlockDisturbance
from observation_policy import (METHODS, PeriodicRGB, SAMPLE_EVERY, action_history, model_frames, confirmed_failure,
                                continuous_monitoring, validate_observation, VisualFailure)
ROBOTWIN = ROOT / 'RoboTwin'
os.chdir(ROBOTWIN)
sys.path.insert(0, str(ROBOTWIN))

import sapien
import yaml
import cv2
from PIL import Image, ImageDraw
from envs.handover_block import handover_block
from envs.utils import ArmTag
from skills import (COMPOUND_RECOVERIES, RIGHT_GRASP, RIGHT_LIFT, RIGHT_HORIZONTAL, SHARED,
                    RightGripFailure, NoSmallEndPath, PlanningFailure,
                    SkillExecutor, recovery_steps, validate_actions)


class EpisodeStop(Exception):
    pass


class RecoveryRequested(Exception):
    def __init__(self, decision):
        self.decision = decision


def apply_final_action_policy(action, decision):
    """Interpret explicit visual evidence for the completed final action only.

    A missing verdict is not evidence that no failure was observed. The final
    result is a visual default, separate from the independent task evaluator.
    """
    if action.get('final_action') is True and action.get('type') == 'skill_failed':
        if decision.get('status') == 'success':
            return {**decision, 'status': 'failed', 'actions': []}
        return decision
    if not (action.get('final_action') is True and action.get('type') == 'skill_completed'):
        return decision
    visible_failure = decision.get('visible_failure')
    if type(visible_failure) is not bool:
        raise ValueError('final action requires a boolean visible_failure verdict')
    decision = dict(decision)
    if not visible_failure:
        decision.update(status='success', actions=[])
    elif decision.get('status') != 'recover' or not decision.get('actions'):
        decision.update(status='failed', actions=[])
    return decision


class FrameScene:
    """Record RGB at fixed physics-step intervals without advancing the scene."""
    def __init__(self, scene, task, out, camera, frame_count, sample_every, max_steps):
        self.scene, self.task, self.out, self.camera = scene, task, out, camera
        self.frames = deque(maxlen=frame_count)
        self.frame_records = []
        self.steps, self.sample_every, self.max_steps = 0, sample_every, max_steps
        self.clock = PeriodicRGB(sample_every)
        self.disturbance = None
        self.before_step = None
        self.motion_check = None
        self.release = None
        self.video_writer = None
        self.video_frames = 0
        self.trace_left = os.environ.get('TRACE_LEFT_CONTACTS') == '1'
        self.active_skill = 'idle'

    def trace_left_contacts(self):
        robot = self.task.robot
        entity = robot.left_entity
        joints = entity.get_active_joints()
        names = [j.get_name() for j in joints]
        indices = [names.index(name) for name in robot.left_arm_joints_name]
        actual = entity.get_qpos()
        pairs = {}
        for contact in self.scene.get_contacts():
            links = sorted(body.entity.name for body in contact.bodies)
            if not all(name.startswith('fl_') for name in links):
                continue
            peak = max((math.hypot(*point.impulse) for point in contact.points), default=0.)
            if peak > 1e-6:
                pairs['+'.join(links)] = peak
        row = dict(step=self.steps, skill=self.active_skill, contacts=pairs,
                   actual=[math.degrees(actual[i]) for i in indices],
                   target=[math.degrees(joints[i].get_drive_target()[0]) for i in indices])
        with (self.out / 'left_contacts.jsonl').open('a') as stream:
            print(json.dumps(row), file=stream)


    def __getattr__(self, name):
        return getattr(self.scene, name)

    def capture(self):
        if self.frame_records and self.frame_records[-1]['physics_step'] == self.steps:
            return
        self.task._update_render()
        self.task.cameras.update_picture()
        rgb = self.task.cameras.get_rgb()[self.camera]['rgb']
        path = self.out / f'frame_{len(self.frame_records) + 1:05d}.png'
        Image.fromarray(rgb).save(path)
        self.frames.append(path)
        self.frame_records.append({'image': path.name, 'physics_step': self.steps,
                                   'wall_time': time.time()})

    def capture_video(self):
        self.task._update_render()
        self.task.cameras.update_picture()
        camera = self.task.cameras.get_rgb()[self.camera]['rgb']
        frame = cv2.cvtColor(camera, cv2.COLOR_RGB2BGR)
        if self.video_writer is None:
            height, width = frame.shape[:2]
            self.video_writer = cv2.VideoWriter(str(self.out / 'raw.mp4'),
                                                cv2.VideoWriter_fourcc(*'mp4v'),
                                                10.0, (width, height))
            if not self.video_writer.isOpened():
                raise RuntimeError('video writer could not be opened')
        self.video_writer.write(frame)
        self.video_frames += 1

    def step(self):
        if self.before_step is not None:
            self.before_step()
        if self.steps >= self.max_steps:
            raise EpisodeStop('physics_budget_exhausted')
        if self.release is None:
            self.scene.step()
        else:
            self.release.step(self.steps, self.scene.step)
        self.steps += 1
        if self.trace_left:
            self.trace_left_contacts()
        if self.steps % 25 == 0:
            self.capture_video()
        if self.steps % self.sample_every == 0:
            self.capture()
            frame = self.frames[-1]
            if self.disturbance:
                frame = self.disturbance.sample(self.steps, frame)
            self.clock.add(self.steps, frame)
        if self.motion_check is not None:
            self.motion_check()


def setup(seed, out, robot_dir=None):
    from curobo.wrap.reacher.motion_gen import MotionGenConfig
    cfg = yaml.safe_load((ROBOTWIN / 'env_cfg/task_config/demo_clean.yml').read_text())
    robot_dir = Path(robot_dir).resolve() if robot_dir else ROBOTWIN / 'assets/embodiments/aloha-agilex'
    robot_cfg = yaml.safe_load((robot_dir / 'config.yml').read_text())
    cfg.update(task_name='handover_block', task_config='multiframe_monitor',
               left_robot_file=str(robot_dir), right_robot_file=str(robot_dir),
               left_embodiment_config=robot_cfg, right_embodiment_config=robot_cfg,
               dual_arm_embodied=True, render_freq=0, collect_data=False,
               save_data=False, need_plan=True, save_path=str(out))
    random.seed(seed)
    task = handover_block()
    original_load = MotionGenConfig.load_from_robot_config
    def load_with_obstacle_cache(*args, **kwargs):
        kwargs['collision_cache'] = {'obb': 4, 'mesh': 2}
        return original_load(*args, **kwargs)
    MotionGenConfig.load_from_robot_config = staticmethod(load_with_obstacle_cache)
    try:
        task.setup_demo(now_ep_num=0, seed=seed, **cfg)
    except Exception:
        if hasattr(task, 'scene'):
            task.close_env()
        raise
    finally:
        MotionGenConfig.load_from_robot_config = staticmethod(original_load)
    return task


def disturb(task, scene):
    original = task.box.get_pose()
    task.box.actor.set_pose(sapien.Pose([-0.15, float(original.p[1]), 0.77 + task.table_z_bias],
                                       [math.sqrt(0.5), 0, math.sqrt(0.5), 0]))
    body = task.box.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
    body.set_linear_velocity([0, 0, 0])
    body.set_angular_velocity([0, 0, 0])
    for _ in range(150):
        scene.step()
    pose = task.box.get_pose()
    return {'type': 'initial_horizontal', 'position': pose.p.tolist(),
            'quaternion_wxyz': pose.q.tolist()}


def run_episode(seed, monitor, output_root, camera='head_camera', frame_count=4,
                sample_every=SAMPLE_EVERY, initial_disturbance=True, max_steps=20000,
                max_model_calls=100, max_recoveries=3, scene_a=False, robot_dir=None,
                lift_distance_m=0.1, rotate_before_lift=False, end_after_adjust=False,
                grasp_contact=None, end_after_lift=False, rotate_after_lift=False,
                slip_every=0, slip_confirmations=2, method='M', continuous=None, release_config=None, disturbance_case=None):
    if continuous is None:
        continuous = not slip_every
    continuous = continuous and continuous_monitoring(method)
    disturbance = None
    if disturbance_case is not None:
        if release_config or not continuous or scene_a or slip_every:
            raise ValueError('block plans require periodic RGB only, without another disturbance')
        disturbance = BlockDisturbance(disturbance_case, seed)
        if disturbance.group == 'G1':
            release_config = ReleaseConfig(**disturbance_case['release_config'])
    if continuous and slip_every:
        raise ValueError('choose general monitoring or the separate slip experiment')
    if method not in METHODS or (method == 'B2' and (slip_every or scene_a)):
        raise ValueError('B2 requires RGB-only mode with slip monitoring disabled')
    if slip_every < 0 or slip_confirmations < 1 or sample_every < 1:
        raise ValueError('invalid slip monitoring interval or confirmation count')
    if continuous and initial_disturbance and 4 * sample_every < 150:
        raise ValueError('first check would precede completion of the 150-step scene setup')
    if continuous and frame_count != 4:
        raise ValueError('periodic observations require four samples')
    if frame_count < 2:
        raise ValueError('frame_count must be at least 2')
    default_lift = validate_actions([{'skill': 'lift', 'target': 'current_target',
                                      'distance_m': lift_distance_m}])[0]
    default_grasp = validate_actions([{'skill': 'grasp', 'target': 'current_target',
                                       **({'contact': grasp_contact} if grasp_contact is not None else {})}])[0]
    out = Path(output_root).resolve() / f'seed_{seed}'
    out.mkdir(parents=True, exist_ok=False)
    record = {'seed': seed, 'method': method, 'camera': camera,
              'max_steps': max_steps, 'max_model_calls': max_model_calls, 'max_recoveries': max_recoveries,
              'model': getattr(monitor, 'model', None), 'input_frame_limit': 1 if method == 'B2' else (4 if continuous else frame_count), 'sample_every': sample_every,
              'frame_count': frame_count, 'views': [camera], 'stages': [], 'observations': [],
              'recoveries': 0, 'reset_during_episode': False, 'scene_a': scene_a,
              'lift_distance_m': lift_distance_m, 'rotate_before_lift': rotate_before_lift,
              'end_after_adjust': end_after_adjust, 'grasp_contact': grasp_contact,
              'end_after_lift': end_after_lift, 'rotate_after_lift': rotate_after_lift}
    if robot_dir is not None:
        record['robot_config_dir'] = str(Path(robot_dir).resolve())
    history, task, scene = [], None, None
    record['skills'] = []
    if disturbance:
        record['block_disturbance'] = disturbance.report
    record.update(continuous=continuous, slip_every=slip_every, slip_confirmations=slip_confirmations)
    current_stage = 'initial'
    started = time.monotonic()

    def observe(action, frames):
        if continuous:
            # No extra visual requests at a skill boundary. Hold only when a
            # verdict is necessary before proceeding (including safe transfer).
            clock = scene.clock
            if action.get('error_code') == 'visual_failure' and action.get('failure_reason') == 'dropped':
                # The current tick already confirmed the drop. Do not resubmit RGB.
                raise RecoveryRequested(dict(record['observations'][-1]['decision'],
                    status='recover', resume='retry_stage', actions=[{'skill':'recover_dropped'}]))
            required = (action['type'] == 'skill_failed' or action.get('final_action')
                        or action.get('handover_checkpoint')
                        or action.get('skill') == 'recover_giver_retreat')
            if not clock.due(scene.steps) and not required:
                return dict(status='running', actions=[], resume='continue', evidence='')
            if len(record['observations']) >= max_model_calls:
                raise EpisodeStop('model_budget_exhausted')
            while not clock.due(scene.steps):
                scene.step()
            frames = clock.take(scene.steps)
            action = dict(action, periodic=True, physics_step=scene.steps)
        if len(record['observations']) >= max_model_calls:
            raise EpisodeStop('model_budget_exhausted')
        candidates = frames
        frames = model_frames(candidates, method)
        validate_observation(method, action['type'], frames)
        if disturbance:
            disturbance.sent(frames)
        model_decision = monitor.decide(frames, current_stage, action,
                                        [] if continuous or method == 'B2' else action_history(history))
        if action['type'] == 'execution_check':
            decision = model_decision
        elif action.get('error_code') == 'visual_failure' and action.get('failure_reason') == 'dropped':
            decision = dict(model_decision, status='recover', failure_reason='dropped',
                            actions=[{'skill':'recover_dropped'}])
        elif (model_decision.get('status') == 'recover' and model_decision.get('failure_reason') == 'dropped'
                and (not action.get('final_action') or not action.get('skill_completed')
                     or model_decision.get('visible_failure') is True)):
            decision = dict(model_decision, actions=[{'skill': 'recover_dropped'}])
        else:
            decision = apply_final_action_policy(action, model_decision)
        event = {'stage': current_stage, 'action': action, 'physics_step': scene.steps,
                 'candidate_frames': [str(p.relative_to(out)) for p in candidates],
                 'frames': [str(p.relative_to(out)) for p in frames], 'skill_completed': action.get('skill_completed', False),
                 'decision': decision,
                 'usage': getattr(monitor, 'last_usage', {})}
        raw_decision = getattr(monitor, 'last_raw_decision', None)
        if raw_decision is None and decision != model_decision:
            raw_decision = model_decision
        if raw_decision is not None and raw_decision != decision:
            event['raw_model_decision'] = raw_decision
        record['observations'].append(event)
        if action['type'] == 'execution_check':
            event['intervene'] = confirmed_failure(decision)
            if event['intervene']:
                raise VisualFailure(decision)
            return decision
        history.append({'stage': current_stage, 'action': action,
                        'status': decision['status'], 'evidence': decision['evidence']})
        if 'slip_state' in decision:
            history[-1]['slip_state'] = decision['slip_state']
        if action.get('type') == 'skill_in_progress':
            # Mid-trajectory decisions are observations only. The controller
            # owns the consecutive-window threshold and the recovery action.
            if decision['status'] == 'failed':
                raise EpisodeStop('task_failed')
            return decision
        if decision['status'] == 'failed':
            raise EpisodeStop('task_failed')
        if decision['status'] == 'recover' and decision.get('failure_reason') == 'dropped':
            raise RecoveryRequested(decision)
        if decision['status'] != 'uncertain' and any(
                isinstance(a, dict) and a.get('skill') == 'recover_slipping' for a in decision['actions']):
            raise EpisodeStop('slip_recovery_requires_confirmed_motion')
        if action.get('slip_recovery'):
            if not action['skill_completed'] or decision['status'] == 'recover':
                raise EpisodeStop('slip_recovery_failed')
            return decision
        if action.get('compound_recovery') in ('recover_lift_unreachable', RIGHT_LIFT) and (
                action['skill'] == 'check_grasp' and not action['skill_completed']):
            raise EpisodeStop('lift_failed')
        if decision['status'] != 'uncertain' and any(
                isinstance(a, dict) and a.get('skill') == 'recover_dropped' for a in decision['actions']):
            raise EpisodeStop('drop_recovery_requires_confirmed_drop')
        if action.get('handover_checkpoint'):
            # Never run arbitrary model actions while both arms share the load.
            if decision['status'] not in ('running', 'success', 'uncertain', 'recover'):
                raise EpisodeStop('invalid_handover_decision')
            if decision['actions'] and decision['status'] in ('running', 'success'):
                raise EpisodeStop('conflicting_handover_decision')
            return decision
        # Uncertainty is advisory: neither stop nor execute its suggested actions.
        if decision['status'] != 'uncertain' and decision['actions']:
            raise RecoveryRequested(decision)
        return decision

    try:
        task = setup(seed, out, robot_dir=robot_dir) if robot_dir is not None else setup(seed, out)
        scene = FrameScene(task.scene, task, out, camera, frame_count, sample_every, max_steps)
        scene.disturbance = disturbance
        if release_config:
            scene.release = GripperRelease(release_config, seed)
            record['gripper_release'] = scene.release.report
        task.scene = scene
        scene.capture_video()
        if initial_disturbance:
            record['disturbance'] = disturb(task, scene)
        initial_right = task.box.get_pose().p[0] >= 0
        # This tag is the handover giver. Independent right actions carry their own arm.
        arm = ArmTag('left')
        executor = SkillExecutor(task, arm)
        executor.drop_lift_distance = lift_distance_m
        # Periodic runs start the baseline grasp without a separate initial request.
        scene.capture()
        record['check_every'] = scene.clock.period if continuous else None
        while len(scene.frames) < frame_count and not (continuous and scene.clock.due(scene.steps)):
            scene.step()
        auto_used = set()

        def motion_monitor(action):
            name = action['skill']
            if not slip_every or name not in ('lift', 'align_held_x', 'handover_adjust',
                                              'receiver_closed', 'handover_transfer', 'place', 'lower_slipping'):
                return None
            start_step = scene.steps
            first = len(scene.frame_records) - 1
            consecutive = 0
            holder = action.get('holding_arm', str(arm))
            if name in ('place', 'handover_transfer'):
                holder = 'right' if str(arm) == 'left' else 'left'

            def check():
                nonlocal consecutive, first, start_step
                # During intentional opening neither a stable giver nor a sole
                # receiver can be assumed. Start a fresh window after opening.
                if (name == 'handover_transfer' and
                        getattr(executor, 'handover_transfer_diagnostics', {}).get('phase') != 'giver_retreat'):
                    first = -1
                    start_step = scene.steps
                    return
                if first == -1:
                    scene.capture()
                    first = len(scene.frame_records) - 1
                    start_step = scene.steps
                if (scene.steps - start_step) % slip_every:
                    return
                if name == 'place' and getattr(executor, 'place_diagnostics', {}).get('phase') == 'release':
                    return
                scene.capture()
                window = scene.frame_records[max(first, len(scene.frame_records) - frame_count):]
                if len(window) < 2:
                    return
                label = dict(type='skill_in_progress', skill='handover_transfer' if name == 'receiver_closed' else name,
                             skill_completed=False,
                             holding_arm=holder, frame_steps=[f['physics_step'] for f in window])
                if name in ('receiver_closed', 'handover_transfer'):
                    label['transfer_phase'] = 'receiving' if name == 'receiver_closed' else 'giver_retreat'
                frames = [out / f['image'] for f in window]
                try:
                    result = observe(label, frames)
                except EpisodeStop:
                    raise
                except Exception as exc:
                    raise EpisodeStop('motion_monitor_error: ' + str(exc)) from exc
                state = result.get('slip_state')
                if result['status'] == 'uncertain':
                    state = 'uncertain'
                if state not in ('stable', 'slipping', 'dropped', 'uncertain'):
                    raise EpisodeStop('invalid_slip_state')
                consecutive = consecutive + 1 if state == 'slipping' else 0
                record['observations'][-1]['slip_count'] = consecutive
                if state == 'dropped':
                    recovery = 'recover_dropped'
                elif consecutive >= slip_confirmations and name != 'lower_slipping':
                    recovery = 'recover_slipping'
                else:
                    return
                raise RecoveryRequested(dict(status='recover', actions=[dict(skill=recovery)],
                                             resume='retry_stage', interrupted_skill=name,
                                             holding_arm=holder, evidence=result['evidence']))
            return check

        def progress_monitor(action):
            # Defer until the next step so a sampled endpoint is judged only once.
            first_step = scene.steps
            def check():
                if not scene.clock.due(scene.steps):
                    return
                label = dict(type='execution_check', skill=action['skill'], parameters=action,
                             skill_completed=False, start_step=first_step, physics_step=scene.steps)
                if action['skill'] in ('receiver_closed', 'partial_release', 'handover_transfer'):
                    label['giving_arm'] = str(arm)
                    label['phase'] = getattr(executor, 'handover_transfer_diagnostics', {}).get('phase')
                if action['skill'] == 'place':
                    label['phase'] = getattr(executor, 'place_diagnostics', {}).get('phase')
                try:
                    observe(label, [])
                except (EpisodeStop, VisualFailure):
                    raise
                except Exception as exc:
                    raise EpisodeStop('progress_monitor_error: ' + str(exc)) from exc
            return check

        def execute_skill(action, operation=None):
            # Save the starting frame separately from the rolling window so it
            # cannot be displaced by a long skill's intermediate samples.
            scene.capture()
            start = len(scene.frame_records) - 1
            error = None
            error_code = None
            no_small_end_path = False
            dropped = False
            if continuous:
                scene.before_step = progress_monitor(action)
            scene.active_skill = action['skill']
            scene.motion_check = motion_monitor(action)
            offset_error = 'aborted'
            if disturbance:
                side = 'right' if action['skill'] == 'receiver_closed' else action.get('arm', str(arm))
                executor.offset_case = disturbance.begin(action['skill'], side, scene.steps,
                                                         record['recoveries'] > 0)
            if scene.release:
                scene.release.begin(task, action['skill'], scene.steps)
            try:
                if operation is None:
                    executor.execute(action)
                else:
                    operation()
                offset_error = None
            except VisualFailure as failure:
                executor.stop_motion()
                error = error_code = 'visual_failure'
                dropped = failure.dropped
            except RecoveryRequested as request:
                executor.stop_motion()
                history[-1]['interrupted_for'] = request.decision['actions'][0]['skill']
                record['skills'].append(dict(
                    action=dict(type='skill_interrupted', skill=action['skill'], parameters=action,
                                skill_completed=False, recovery=request.decision['actions'][0]['skill']),
                    physics_step=scene.steps, frames=record['observations'][-1]['frames']))
                raise
            except EpisodeStop:
                raise
            except Exception as exc:
                no_small_end_path = isinstance(exc, NoSmallEndPath)
                error = f'{type(exc).__name__}: {exc}'
                error_code = 'planning_failed' if isinstance(exc, PlanningFailure) else 'execution_error'
                if isinstance(exc, RightGripFailure):
                    error_code = 'right_grip_unverified'
                # A new plan starts from the current physical state; this does
                # not reset the simulator or undo any completed motion.
                task.plan_success = True
            finally:
                scene.before_step = None
                scene.motion_check = None
                scene.active_skill = 'idle'
                if disturbance and executor.offset_case is not None:
                    executor.offset_case.end(scene.steps, error_code or offset_error)
                    executor.offset_case = None
                if scene.release:
                    scene.release.end(scene.steps)
            # Only a returned skill gets a completed marker. Never overwrite
            # the original camera frame, even when its step was just sampled.
            scene.capture()
            samples = scene.frame_records[start:]
            previous = samples[:-1] or samples[:1]
            limit = frame_count - 1
            if continuous:
                previous = samples[:-1][-3:]
            elif len(previous) > limit:
                if limit == 1:
                    previous = previous[:1]
                else:
                    previous = [previous[i * (len(previous) - 1) // (limit - 1)]
                                for i in range(limit)]
            before = [out / item['image'] for item in previous]
            final = out / samples[-1]['image']
            marked = out / f'{"failed" if error else "completed"}_{len(record["skills"]) + 1:05d}.png'
            with Image.open(final) as source:
                marked_image = source.convert('RGB')
            draw = ImageDraw.Draw(marked_image)
            width, height = marked_image.size
            draw.rectangle((0, height - 20, width, height), fill='black')
            draw.text((4, height - 18), f'SKILL {"FAILED" if error else "COMPLETE"}: {action["skill"]}', fill='white')
            marked_image.save(marked)
            label = {'type': 'skill_failed' if error else 'skill_completed', 'skill': action['skill'],
                     'parameters': action, 'skill_completed': error is None}
            if continuous:
                label['end_step'] = scene.steps
            if action['skill'] == 'lift':
                label['holding_arm'] = action.get('arm', str(arm))
            if action['skill'] in ('handover_adjust', 'right_upright'):
                # Only the pass/fail result is public in normal mode; the
                # measured pose and angle remain in the diagnostic record.
                label['verticality_verified'] = error is None
            if action['skill'] == 'handover_transfer' and error:
                label['handover_phase'] = getattr(executor, 'handover_transfer_diagnostics', {}).get('phase')
            if error:
                label['error'] = error
                label['error_code'] = error_code
            if dropped:
                label['failure_reason'] = 'dropped'
            if scene_a and action['skill'] in ('lift', 'align_held_x'):
                import numpy as np
                import transforms3d as t3d
                axis = t3d.quaternions.quat2mat(task.box.get_pose().q)[:, 2]
                label['block_axis_world'] = axis.tolist()
                label['block_axis_x_angle_deg'] = float(np.degrees(np.arccos(np.clip(abs(axis[0]), 0, 1))))
            skill_record = {'action': label, 'physics_step': scene.steps, 'frames': [p.name for p in before + [marked]]}
            if action['skill'] == 'right_upright':
                skill_record['right_upright'] = getattr(executor, 'right_upright_diagnostics', {})
            if action['skill'] in ('right_upright', 'place') or (
                    action.get('arm') == 'right' and action['skill'] in ('grasp', 'lift', 'align_held_x')):
                skill_record['right_grip'] = getattr(executor, 'right_grip_diagnostics', {})
            if action['skill'] == 'recover_giver_retreat':
                skill_record['handover_transfer'] = dict(getattr(executor, 'handover_transfer_diagnostics', {}))
            if action['skill'] == 'recover_dropped':
                skill_record['drop_recovery'] = getattr(executor, 'drop_diagnostics', {})
            if action['skill'] == 'single_finger_hook':
                skill_record['hook'] = executor.hook_diagnostics
            if action['skill'] == 'check_grasp':
                skill_record['contact_check'] = getattr(executor, 'grasp_check_diagnostics', {})
            if action['skill'] == 'small_end_grasp':
                skill_record['height_alignment'] = getattr(executor, 'small_end_alignment', [])
                skill_record['no_small_end_path'] = no_small_end_path
            if action['skill'] == 'grasp':
                skill_record['grasp_search'] = getattr(executor, 'grasp_search_diagnostics', {})
            if action['skill'] == 'retreat_gripper':
                skill_record['retreat'] = getattr(executor, 'retreat_diagnostics', {})
            if action['skill'] == 'align_held_x':
                skill_record['x_alignment'] = getattr(executor, 'x_alignment_diagnostics', {})
            if action['skill'] == 'handover_adjust':
                skill_record['handover_adjustment'] = getattr(executor, 'handover_adjust_diagnostics', {})
            if operation is not None and action['skill'] not in ('lower_slipping', 'release_supported'):
                skill_record['handover_transfer'] = dict(getattr(executor, 'handover_transfer_diagnostics', {}))
            if action['skill'] == 'place':
                skill_record['place_planning'] = getattr(executor, 'place_diagnostics', {})
            record['skills'].append(skill_record)
            return label, before + [marked]

        def before_automatic_step(label, frames, next_skill):
            # Consume a due tick before handing off to an automatic follow-up.
            if continuous or method == 'B2':
                observe(dict(label, next_automatic_skill=next_skill), frames)

        def execute_with_recovery(action):
            name = action['skill']
            if name == 'single_finger_hook':
                auto_used.add('small_end_grasp')
            label, frames = execute_skill(action)
            if (label.get('error_code') != 'planning_failed' or action.get('arm', str(arm)) != 'left'
                    or name in auto_used or record['recoveries'] >= max_recoveries):
                return label, frames
            if not (name == 'small_end_grasp' and record['skills'][-1]['no_small_end_path']
                    and executor.hook_available()):
                return label, frames
            recovery = {'skill': 'single_finger_hook', 'target': 'current_target'}
            before_automatic_step(label, frames, recovery['skill'])
            auto_used.add(name)
            record['recoveries'] += 1
            recovery_label, frames = execute_skill(recovery)
            if not recovery_label['skill_completed']:
                recovery_label['automatic_recovery'] = recovery['skill']
                return recovery_label, frames
            before_automatic_step(recovery_label, frames, name)
            retry, frames = execute_skill(action)
            retry['automatic_recovery'] = recovery['skill']
            return retry, frames

        def transfer_with_checks():
            def checkpoint(name, operation):
                label, frames = execute_skill({'skill': name}, operation)
                label['handover_checkpoint'] = name
                label['giving_arm'] = str(arm)
                decision = observe(label, frames)
                if not label['skill_completed']:
                    if (name == 'receiver_closed' and label.get('error_code') == 'visual_failure'
                            and decision['status'] == 'recover'
                            and decision.get('failure_reason') in ('tilted','receiver_missed','grippers_close','giver_slip')):
                        return decision
                    raise EpisodeStop(name + '_failed')
                return decision

            while True:
                decision = checkpoint('receiver_closed', executor.receive_handover)
                if decision['status'] != 'recover':
                    break
                reason = decision.get('failure_reason')
                if reason not in ('tilted', 'receiver_missed', 'grippers_close', 'giver_slip'):
                    raise EpisodeStop('missing_handover_failure_reason')
                if record['recoveries'] >= max_recoveries:
                    raise EpisodeStop('recovery_budget_exhausted')
                record['recoveries'] += 1
                # Release only the receiver, then restore the giver's pose and
                # repeat the original verticality and approach checks.
                withdraw = (executor.withdraw_slipping_receiver
                            if record['skills'][-1]['action'].get('error_code') == 'visual_failure'
                            else executor.withdraw_receiver)
                if checkpoint('withdraw_receiver', withdraw)['status'] == 'recover':
                    raise EpisodeStop('receiver_withdrawal_anomaly')
                previous = next(item['action']['parameters'] for item in reversed(record['skills'])
                                if item['action']['skill'] == 'handover_adjust')
                try:
                    retry = executor.retry_adjustment(previous, reason)
                except PlanningFailure as exc:
                    raise EpisodeStop(str(exc)) from exc
                adjusted, frames = execute_skill(retry)
                adjusted['retry_reason'] = reason
                adjusted['handover_checkpoint'] = 'readjust'
                adjusted['giving_arm'] = str(arm)
                if observe(adjusted, frames)['status'] == 'recover' or not adjusted['skill_completed']:
                    raise EpisodeStop('handover_readjust_failed')
            if checkpoint('partial_release', executor.partial_release)['status'] == 'recover':
                raise EpisodeStop('partial_release_anomaly')
            return execute_skill({'skill': 'handover_transfer'}, executor.finish_handover)

        def execute_and_observe(action, lift_action=None, compound=None):
            if action['skill'] == 'handover':
                execute_and_observe({'skill': 'handover_adjust'})
            if action['skill'] in ('handover', 'handover_transfer'):
                label, frames = transfer_with_checks()
            elif compound:
                label, frames = execute_skill(action)
                label['compound_recovery'] = compound
            else:
                label, frames = execute_with_recovery(action)
            final_action = action['skill'] == 'place' and current_stage == 'place'
            if final_action:
                label['final_action'] = True
            probed = False
            right = action.get('arm') == 'right'
            if action['skill'] == 'grasp' and label['skill_completed'] and (right or not rotate_before_lift):
                # A grasp alone cannot establish a stable hold: lift first.
                lift = lift_action or default_lift
                if right:
                    lift = dict(lift, arm='right')
                before_automatic_step(label, frames, lift['skill'])
                label, frames = execute_with_recovery(lift)
                label['grasp_probe'] = True
                probed = label['skill_completed']
            elif action['skill'] in ('handover', 'handover_transfer') and label['skill_completed']:
                # Observe the block after the transfer has had time to settle.
                before_release = frames[0]
                transfer_frames = frames
                followup = {'skill': 'wait', 'steps': 125}
                before_automatic_step(label, frames, followup['skill'])
                label, frames = execute_skill(followup)
                # A drop during opening or retreat can precede the entire wait.
                if continuous or method == 'B2':
                    label = dict(label, after_skill=action['skill'])
                else:
                    if continuous:
                        frames = transfer_frames[:-1] + frames
                    else:
                        frames = [before_release] + frames[:frame_count - 2] + frames[-1:]
                    if label['skill_completed']:
                        label = {'type': 'post_handover_observation', 'skill': action['skill'],
                                 'followup': followup, 'skill_completed': True}
                    else:
                        label['after_skill'] = action['skill']
            if compound:
                label['compound_recovery'] = compound
            try:
                result = observe(label, frames)
                if (label['skill'] == 'lift' and label.get('error_code') == 'planning_failed'
                        and str(arm) == 'left' and ('right_lift' if right else 'lift') not in auto_used
                        and (not right or result['status'] == 'recover')
                        and record['recoveries'] < max_recoveries):
                    # Preserve automatic fallback if the monitor supplied no plan.
                    raise RecoveryRequested(dict(status='recover', resume='retry_stage',
                        actions=[{'skill': RIGHT_LIFT if right else 'recover_lift_unreachable'}], automatic=True))
                if (right and label.get('error_code') == 'right_grip_unverified'
                        and label['skill'] in ('grasp', 'lift') and result['status'] == 'recover'
                        and RIGHT_HORIZONTAL not in auto_used and record['recoveries'] < max_recoveries):
                    raise RecoveryRequested(dict(status='recover', resume='retry_stage',
                        actions=[{'skill': RIGHT_HORIZONTAL}], automatic=True))
                if (right and label['skill'] == 'grasp' and label.get('error_code') == 'planning_failed'
                        and result['status'] == 'recover' and RIGHT_GRASP not in auto_used
                        and record['recoveries'] < max_recoveries):
                    raise RecoveryRequested(dict(status='recover', resume='retry_stage',
                        actions=[{'skill': RIGHT_GRASP}], automatic=True))
                if (compound == 'recover_grasp_unreachable' and label['skill'] == 'small_end_grasp'
                        and record['skills'][-1]['no_small_end_path'] and 'small_end_grasp' not in auto_used
                        and record['recoveries'] < max_recoveries and executor.hook_available()):
                    raise RecoveryRequested(dict(status='recover', resume='retry_stage',
                        actions=[dict(record['compound_recoveries'][-1]['action'], skill='recover_far_object')],
                        automatic=True))
                if compound and result['status'] == 'recover' and not result['actions']:
                    raise EpisodeStop('compound_recovery_interrupted')
                if not label['skill_completed'] and not final_action:
                    # A failed prerequisite cannot silently advance to the
                    # next stage, even if the monitor gives no recovery.
                    raise EpisodeStop(label['skill'] + '_failed')
                if final_action:
                    if not label['skill_completed']:
                        # Failed execution may recover only by an explicit
                        # recovery request; it cannot advance as success.
                        raise EpisodeStop('final_skill_failed')
                    # Completed final action has now been visually observed.
                    return None, probed
                return result, probed
            except RecoveryRequested as request:
                if not label['skill_completed']:
                    # A failed prerequisite cannot be skipped by a generic next_stage.
                    request.decision = dict(request.decision, resume='retry_stage')
                    request.decision['_failed_skill'] = label['skill']
                request.grasp_probe = probed
                raise

        def select_route(right):
            nonlocal stages, alignment_scheduled
            if right:
                route = recovery_steps({'skill': RIGHT_HORIZONTAL}, default_grasp, default_lift)[1:]
                stages = [(step['skill'], step) for step in route]
                if end_after_lift:
                    stages = stages[:2]
                elif end_after_adjust:
                    stages = stages[:-1]
                alignment_scheduled = True
            else:
                stages = original_stages.copy()
                alignment_scheduled = rotate_before_lift or rotate_after_lift

        def right_route():
            return stages[0][1].get('arm') == 'right'

        def run_compound(action, decision):
            nonlocal index, current_stage
            name = action['skill']
            last = record['observations'][-1]['action']
            right = name in (RIGHT_GRASP, RIGHT_HORIZONTAL, RIGHT_LIFT)
            if decision['status'] != 'recover':
                raise EpisodeStop('invalid_recovery_stage')
            grasp, lift = default_grasp, default_lift
            lifting = name in ('recover_lift_unreachable', RIGHT_LIFT)
            if lifting:
                key = 'right_lift' if right else 'lift'
                if (current_stage not in ('grasp', 'lift') or last.get('skill') != 'lift'
                        or last.get('error_code') != 'planning_failed' or key in auto_used
                        or (last['parameters'].get('arm') == 'right') != right or right != right_route()):
                    raise EpisodeStop('lift_recovery_unavailable')
                auto_used.add(key)
                lift = last['parameters']
            elif name == RIGHT_HORIZONTAL:
                if not (current_stage == 'grasp' or right_route()):
                    raise EpisodeStop('invalid_right_regrasp_stage')
                auto_used.add(RIGHT_HORIZONTAL)
                select_route(True)
                index, current_stage = 0, 'grasp'
            else:
                from_drop = decision.get('drop_pull') and right_route() == right
                if current_stage != 'grasp' or not (from_drop or last['type'] == 'initial_observation'
                        or last.get('skill') == 'recover_dropped' and last.get('skill_completed')
                        or last.get('skill') in ('grasp', 'small_end_grasp')
                        and last.get('error_code') in ('planning_failed', 'visual_failure')):
                    raise EpisodeStop('invalid_grasp_recovery_stage')
                if right:
                    if RIGHT_GRASP in auto_used:
                        raise EpisodeStop('right_grasp_recovery_exhausted')
                    auto_used.add(RIGHT_GRASP)
                    select_route(True)
                elif right_route():
                    raise EpisodeStop('unsafe_arm_switch')
                if last.get('skill') == 'grasp' and (last['parameters'].get('arm') == 'right') == right:
                    grasp = last['parameters']
                if name == 'recover_far_object':
                    if 'small_end_grasp' in auto_used or not executor.hook_available():
                        raise EpisodeStop('hook_recovery_unavailable')
                    auto_used.add('small_end_grasp')
            steps = recovery_steps(action, grasp, lift)
            # Alignment, upright and final place use the normal stage loop and final verdict.
            if name == RIGHT_HORIZONTAL:
                steps = steps[:2]
            entry = dict(action=action, start_step=scene.steps, steps=steps,
                         automatic=decision.get('automatic', False), completed=False)
            record.setdefault('compound_recoveries', []).append(entry)
            try:
                for step in steps:
                    _, probed = execute_and_observe(step, compound=name)
                entry['completed'] = True
                if lifting or probed:
                    return next(i + 1 for i, (stage, _) in enumerate(stages) if stage == 'lift')
                return 1
            finally:
                entry['end_step'] = scene.steps

        def recover_slipping(decision):
            def step(name, operation):
                label, frames = execute_skill(dict(skill=name, holding_arm=decision['holding_arm']), operation)
                label['slip_recovery'] = True
                observe(label, frames)

            if decision['interrupted_skill'] == 'receiver_closed':
                step('withdraw_receiver', executor.withdraw_slipping_receiver)
                # Replan from the current object pose, preserving requested parameters.
                previous = next(item['action']['parameters'] for item in reversed(record['skills'])
                                if item['action']['skill'] == 'handover_adjust')
                adjust = next(i for i, (name, _) in enumerate(stages) if name == 'handover_adjust')
                stages[adjust] = ('handover_adjust', previous)
                return adjust
            holder = ArmTag(decision['holding_arm'])
            step('lower_slipping', lambda: executor.lower_slipping(holder))
            step('release_supported', lambda: executor.release_supported(holder))
            return 0

        stages = [('grasp', default_grasp)]
        if rotate_before_lift:
            stages.append(('align_held_x', {'skill': 'align_held_x', 'target': 'current_target'}))
        stages.append(('lift', default_lift))
        if not end_after_lift:
            if rotate_after_lift:
                stages.append(('align_held_x', {'skill': 'align_held_x', 'target': 'current_target'}))
            stages.append(('handover_adjust', {'skill': 'handover_adjust'}))
        if not end_after_adjust and not end_after_lift:
            stages += [('handover_transfer', {'skill': 'handover_transfer'}), ('place', {'skill': 'place'})]
        original_stages = stages.copy()
        index, pending = 0, None
        alignment_scheduled = rotate_before_lift or rotate_after_lift
        if initial_right:
            # Keep the original initial side selection for custom right-side setups.
            select_route(True)
        if method == 'M' and not continuous:
            try:
                observe({'type': 'initial_observation'}, list(scene.frames))
            except RecoveryRequested as request:
                pending = request.decision
        while index < len(stages):
            current_stage = stages[index][0]
            if pending is not None:
                if record['recoveries'] >= max_recoveries:
                    raise EpisodeStop('recovery_budget_exhausted')
                record['recoveries'] += 1
                decision, pending = pending, None
                actions = validate_actions(decision['actions'])
                if actions == [{'skill': 'recover_slipping'}]:
                    try:
                        index = recover_slipping(decision)
                        if index == 0:
                            stages = original_stages.copy()
                            alignment_scheduled = rotate_before_lift or rotate_after_lift
                    except RecoveryRequested as request:
                        pending = request.decision
                    continue
                if actions == [{'skill': 'recover_dropped'}]:
                    # Discard stale recovery commands and dynamic alignment stages.
                    label, frames = execute_skill(actions[0])
                    direct = label['skill_completed'] and getattr(executor, 'direct_right', False)
                    right = getattr(executor, 'drop_arm', None) == 'right'
                    pull = getattr(executor, 'drop_pull', False)
                    next_skill = (RIGHT_GRASP if right else 'recover_grasp_unreachable') if pull else 'grasp'
                    try:
                        if direct:
                            observe(dict(label, next_automatic_skill='place'), frames)
                        else:
                            before_automatic_step(label, frames, next_skill if label['skill_completed'] else None)
                    except RecoveryRequested as request:
                        if not label['skill_completed']:
                            raise EpisodeStop('recover_dropped_failed')
                        pending = request.decision
                    if not label['skill_completed']:
                        raise EpisodeStop('recover_dropped_failed')
                    select_route(right or direct)
                    if pull and pending is None:
                        pending = dict(status='recover', actions=[{'skill': next_skill}],
                                       automatic=True, drop_pull=True, resume='retry_stage')
                    index = (next((i for i,(name,_) in enumerate(stages) if name == 'place'), len(stages))
                             if direct else 0)
                    continue
                failed_skill = decision.get('_failed_skill')
                if actions == [{'skill': 'recover_giver_retreat'}]:
                    if (current_stage != 'handover_transfer' or failed_skill != 'handover_transfer'
                            or executor.handover_transfer_diagnostics.get('phase') != 'giver_retreat'):
                        raise EpisodeStop('invalid_giver_retreat_recovery')
                    label, frames = execute_skill(actions[0])
                    result = observe(label, frames)
                    if not label['skill_completed'] or result['status'] != 'running':
                        raise EpisodeStop('giver_retreat_recovery_unconfirmed')
                    index += 1
                    continue
                try:
                    if actions[0]['skill'] in COMPOUND_RECOVERIES:
                        index = run_compound(actions[0], decision)
                        continue
                    if any(a['skill'] == 'prepare_right_regrasp' for a in actions):
                        raise EpisodeStop('internal_regrasp_step')
                    if (not right_route() and current_stage == 'grasp' and decision['status'] == 'recover'
                            and actions[0]['skill'] == 'grasp' and actions[0].get('arm') == 'right'):
                        select_route(True)
                    if right_route():
                        if any(a['skill'] == 'grasp' for a in actions) and current_stage != 'grasp':
                            raise EpisodeStop('use_supported_right_regrasp')
                        if any(a['skill'].startswith('handover') or a['skill'] == 'single_finger_hook'
                               or a.get('arm') == 'left' for a in actions):
                            raise EpisodeStop('invalid_right_route_action')
                        actions = validate_actions([dict(a, arm='right') if a['skill'] in SHARED else a
                                                    for a in actions])
                    elif any(a.get('arm') == 'right' or a['skill'] == 'right_upright' for a in actions):
                        raise EpisodeStop('right_recovery_requires_right_route')
                    if any(a['skill'] == 'place' for a in actions) and current_stage != 'place':
                        raise EpisodeStop('premature_place')
                    i, probed = 0, False
                    while i < len(actions):
                        action = actions[i]
                        following_lift = (action['skill'] == 'grasp' and i + 1 < len(actions)
                                          and actions[i + 1]['skill'] == 'lift')
                        followup, did_probe = execute_and_observe(action, actions[i + 1] if following_lift else None)
                        probed |= did_probe
                        if followup is None:
                            break
                        i += 2 if following_lift and record['skills'][-1]['action']['skill'] == 'lift' else 1
                    # Resume is meaningful after a completed recovery only.
                    resume = decision.get('resume', 'retry_stage')
                    if followup is None:
                        index = len(stages)
                        continue
                    if followup['status'] != 'uncertain':
                        resume = followup.get('resume', resume)
                    if failed_skill:
                        # Resume only when an explicit replacement has completed.
                        done = [item['skill'] for item in actions]
                        if probed and index < 2:
                            index = 2
                        elif failed_skill == current_stage and failed_skill in done:
                            index += 1
                        elif failed_skill == 'lift' and current_stage == 'grasp' and 'lift' in done:
                            index = 2
                    elif right_route() and probed:
                        index = 2
                    elif right_route() and current_stage in ('align_held_x', 'right_upright') and any(
                            a['skill'] == current_stage for a in actions):
                        index += 1
                    elif probed and index < 2 and resume != 'retry_stage':
                        index = 2
                    elif resume == 'next_stage':
                        index += 1
                except RecoveryRequested as request:
                    if getattr(request, 'grasp_probe', False) and index < 2 and request.decision.get('resume') != 'retry_stage':
                        index = 2
                    pending = request.decision
                continue
            if (current_stage == 'handover_adjust' and not alignment_scheduled
                    and getattr(executor, 'horizontal_left_grasp', False)):
                stages.insert(index, ('align_held_x', {'skill': 'align_held_x', 'target': 'current_target'}))
                alignment_scheduled = True
                continue
            entry = {'stage': current_stage, 'start_step': scene.steps}
            record['stages'].append(entry)
            try:
                action = stages[index][1]
                followup, probed = execute_and_observe(action)
                entry['returned'] = True
                index = 2 if probed and index == 0 else index + 1
            except RecoveryRequested as request:
                if getattr(request, 'grasp_probe', False) and index < 2 and request.decision.get('resume') != 'retry_stage':
                    index = 2
                pending = request.decision
            finally:
                entry['end_step'] = scene.steps
        record['stop_reason'] = 'stages_completed'
    except EpisodeStop as exc:
        record['stop_reason'] = str(exc)
    except Exception as exc:
        record['stop_reason'] = 'executor_error'
        record['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        record['elapsed_seconds'] = round(time.monotonic() - started, 3)
        if task is not None:
            try:
                record['task_success'] = bool(task.check_success())
            except Exception:
                record['task_success'] = None
        if scene is not None:
            if disturbance:
                disturbance.finish(scene.steps, record.get('gripper_release'))
            record['physics_steps'] = scene.steps
            record['frames'] = scene.frame_records
            try:
                scene.capture_video()
            except Exception as exc:
                record['video_error'] = f'{type(exc).__name__}: {exc}'
            if scene.video_writer is not None:
                scene.video_writer.release()
            record['video_frames'] = scene.video_frames
            task.scene = scene.scene
        if task is not None:
            task.close_env()
        if scene is None:
            record['video_error'] = 'scene_not_initialized'
        if scene is not None and scene.video_frames:
            try:
                subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(out / 'raw.mp4'),
                                '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                                str(out / 'episode.mp4')], check=True, timeout=120)
                record['video'] = 'episode.mp4'
            except (OSError, subprocess.SubprocessError) as exc:
                record['video_error'] = f'{type(exc).__name__}: {exc}'
                record['video'] = 'raw.mp4'
        (out / 'result.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    return record
