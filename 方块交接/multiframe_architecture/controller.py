"""RoboTwin controller: monitor each completed skill using sampled RGB frames."""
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
ROBOTWIN = ROOT / 'RoboTwin'
os.chdir(ROBOTWIN)
sys.path.insert(0, str(ROBOTWIN))

import sapien
import yaml
import cv2
from PIL import Image, ImageDraw
from envs.handover_block import handover_block
from envs.utils import ArmTag
from skills import NoSmallEndPath, PlanningFailure, SkillExecutor, validate_actions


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
        self.video_writer = None
        self.video_frames = 0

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
        if self.steps >= self.max_steps:
            raise EpisodeStop('physics_budget_exhausted')
        self.scene.step()
        self.steps += 1
        if self.steps % 25 == 0:
            self.capture_video()
        if self.steps % self.sample_every == 0:
            self.capture()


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
                sample_every=50, initial_disturbance=True, max_steps=20000,
                max_model_calls=100, max_recoveries=3, scene_a=False, robot_dir=None,
                lift_distance_m=0.1, rotate_before_lift=False, end_after_adjust=False,
                grasp_contact=None, end_after_lift=False, rotate_after_lift=False):
    if frame_count < 2:
        raise ValueError('frame_count must be at least 2')
    default_lift = validate_actions([{'skill': 'lift', 'target': 'current_target',
                                      'distance_m': lift_distance_m}])[0]
    default_grasp = validate_actions([{'skill': 'grasp', 'target': 'current_target',
                                       **({'contact': grasp_contact} if grasp_contact is not None else {})}])[0]
    out = Path(output_root).resolve() / f'seed_{seed}'
    out.mkdir(parents=True, exist_ok=False)
    record = {'seed': seed, 'camera': camera, 'sample_every': sample_every,
              'frame_count': frame_count, 'views': [camera], 'stages': [], 'observations': [],
              'recoveries': 0, 'reset_during_episode': False, 'scene_a': scene_a,
              'lift_distance_m': lift_distance_m, 'rotate_before_lift': rotate_before_lift,
              'end_after_adjust': end_after_adjust, 'grasp_contact': grasp_contact,
              'end_after_lift': end_after_lift, 'rotate_after_lift': rotate_after_lift}
    if robot_dir is not None:
        record['robot_config_dir'] = str(Path(robot_dir).resolve())
    history, task, scene = [], None, None
    record['skills'] = []
    current_stage = 'initial'
    started = time.monotonic()

    def observe(action, frames):
        if len(record['observations']) >= max_model_calls:
            raise EpisodeStop('model_budget_exhausted')
        model_decision = monitor.decide(frames, current_stage, action, list(history))
        decision = apply_final_action_policy(action, model_decision)
        event = {'stage': current_stage, 'action': action, 'physics_step': scene.steps,
                 'frames': [p.name for p in frames], 'skill_completed': action.get('skill_completed', False),
                 'decision': decision,
                 'usage': getattr(monitor, 'last_usage', {})}
        raw_decision = getattr(monitor, 'last_raw_decision', None)
        if raw_decision is None and decision != model_decision:
            raw_decision = model_decision
        if raw_decision is not None and raw_decision != decision:
            event['raw_model_decision'] = raw_decision
        record['observations'].append(event)
        history.append({'stage': current_stage, 'action': action,
                        'status': decision['status'], 'evidence': decision['evidence']})
        if decision['status'] == 'failed':
            raise EpisodeStop('task_failed')
        # Uncertainty is advisory: neither stop nor execute its suggested actions.
        if decision['status'] != 'uncertain' and decision['actions']:
            raise RecoveryRequested(decision)
        return decision

    try:
        task = setup(seed, out, robot_dir=robot_dir) if robot_dir is not None else setup(seed, out)
        scene = FrameScene(task.scene, task, out, camera, frame_count, sample_every, max_steps)
        task.scene = scene
        scene.capture_video()
        if initial_disturbance:
            record['disturbance'] = disturb(task, scene)
        arm = ArmTag('left' if task.box.get_pose().p[0] < 0 else 'right')
        executor = SkillExecutor(task, arm)
        # Obtain distinct, time-ordered initial frames before the first decision.
        scene.capture()
        while len(scene.frames) < frame_count:
            scene.step()
        auto_used = set()

        def execute_skill(action):
            # Save the starting frame separately from the rolling window so it
            # cannot be displaced by a long skill's intermediate samples.
            scene.capture()
            start = len(scene.frame_records) - 1
            error = None
            error_code = None
            no_small_end_path = False
            try:
                executor.execute(action)
            except EpisodeStop:
                raise
            except Exception as exc:
                no_small_end_path = isinstance(exc, NoSmallEndPath)
                error = f'{type(exc).__name__}: {exc}'
                error_code = 'planning_failed' if isinstance(exc, PlanningFailure) else 'execution_error'
                # A new plan starts from the current physical state; this does
                # not reset the simulator or undo any completed motion.
                task.plan_success = True
            # Only a returned skill gets a completed marker. Never overwrite
            # the original camera frame, even when its step was just sampled.
            scene.capture()
            samples = scene.frame_records[start:]
            previous = samples[:-1] or samples[:1]
            limit = frame_count - 1
            if len(previous) > limit:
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
            if action['skill'] == 'lift':
                label['holding_arm'] = str(arm)
            if action['skill'] == 'handover_adjust':
                # Only the pass/fail result is public in normal mode; the
                # measured pose and angle remain in the diagnostic record.
                label['verticality_verified'] = error is None
            if error:
                label['error'] = error
                label['error_code'] = error_code
            if scene_a and action['skill'] in ('lift', 'align_held_x'):
                import numpy as np
                import transforms3d as t3d
                axis = t3d.quaternions.quat2mat(task.box.get_pose().q)[:, 2]
                label['block_axis_world'] = axis.tolist()
                label['block_axis_x_angle_deg'] = float(np.degrees(np.arccos(np.clip(abs(axis[0]), 0, 1))))
            skill_record = {'action': label, 'physics_step': scene.steps, 'frames': [p.name for p in before + [marked]]}
            if action['skill'] == 'single_finger_hook':
                skill_record['hook'] = executor.hook_diagnostics
            if action['skill'] == 'check_grasp':
                skill_record['contact_check'] = getattr(executor, 'grasp_check_diagnostics', {})
            if action['skill'] == 'small_end_grasp':
                skill_record['height_alignment'] = executor.small_end_alignment
                skill_record['no_small_end_path'] = no_small_end_path
            if action['skill'] == 'grasp':
                skill_record['grasp_search'] = getattr(executor, 'grasp_search_diagnostics', {})
            if action['skill'] == 'retreat_gripper':
                skill_record['retreat'] = executor.retreat_diagnostics
            if action['skill'] == 'align_held_x':
                skill_record['x_alignment'] = executor.x_alignment_diagnostics
            if action['skill'] == 'handover_adjust':
                skill_record['handover_adjustment'] = getattr(executor, 'handover_adjust_diagnostics', {})
            if action['skill'] == 'handover_transfer':
                skill_record['handover_transfer'] = getattr(executor, 'handover_transfer_diagnostics', {})
            if action['skill'] == 'place':
                skill_record['place_planning'] = getattr(executor, 'place_diagnostics', {})
            record['skills'].append(skill_record)
            return label, before + [marked]

        def execute_with_recovery(action):
            name = action['skill']
            if name == 'single_finger_hook':
                auto_used.add('small_end_grasp')
            label, frames = execute_skill(action)
            if (label.get('error_code') != 'planning_failed' or str(arm) != 'left'
                    or name in auto_used or record['recoveries'] >= max_recoveries):
                return label, frames
            if name == 'lift':
                check, _ = execute_skill({'skill': 'check_grasp'})
                if not check['skill_completed']:
                    return label, frames
                recovery = {'skill': 'pull_toward_camera', 'target': 'current_target', 'distance_m': .14}
            elif (name == 'small_end_grasp' and record['skills'][-1]['no_small_end_path']
                  and executor.hook_available()):
                recovery = {'skill': 'single_finger_hook', 'target': 'current_target'}
            else:
                return label, frames
            auto_used.add(name)
            record['recoveries'] += 1
            recovery_label, frames = execute_skill(recovery)
            if not recovery_label['skill_completed']:
                recovery_label['automatic_recovery'] = recovery['skill']
                return recovery_label, frames
            retry, frames = execute_skill(action)
            retry['automatic_recovery'] = recovery['skill']
            return retry, frames

        def execute_and_observe(action, lift_action=None):
            label, frames = execute_with_recovery(action)
            final_action = action['skill'] == 'place' and current_stage == 'place'
            if final_action:
                label['final_action'] = True
            probed = False
            if action['skill'] == 'grasp' and label['skill_completed'] and not rotate_before_lift:
                # A grasp alone cannot establish a stable hold: lift first.
                lift = lift_action or default_lift
                label, frames = execute_with_recovery(lift)
                label['grasp_probe'] = True
                probed = label['skill_completed']
            elif action['skill'] in ('handover', 'handover_transfer') and label['skill_completed']:
                # Observe the block after the transfer has had time to settle.
                followup = {'skill': 'wait', 'steps': 125}
                label, frames = execute_skill(followup)
                if label['skill_completed']:
                    label = {'type': 'post_handover_observation', 'skill': action['skill'],
                             'followup': followup, 'skill_completed': True}
                else:
                    label['after_skill'] = action['skill']
            try:
                result = observe(label, frames)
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
        index, pending = 0, None
        alignment_scheduled = rotate_before_lift or rotate_after_lift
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
                failed_skill = decision.get('_failed_skill')
                try:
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
