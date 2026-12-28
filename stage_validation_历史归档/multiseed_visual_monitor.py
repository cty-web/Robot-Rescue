"""Development-only RGB monitoring of handover_block; no embedded credentials.

Run with DEEPSEEK_API_KEY set in the process environment, never in this file.
Only PNG data, public stage/action labels and sanitized history go to the API.
Simulator truth and official score are evaluator-only. See the companion notes.
"""
import argparse
import base64
import itertools
import json
import os
import random
import subprocess
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image
from simulation_worker import BudgetExceeded
from structured_skills import Executor, validate_actions

ROOT = Path(__file__).resolve().parent / 'multiseed_visual_monitor'
expert = validation = VideoScene = None
STAGES = ('grasp', 'lift', 'handover', 'place')
LIMITS = {'physics_steps': 20000, 'planner_calls': 600, 'model_calls': 24,
          'recoveries': 3, 'same_frame_retries': 0}


class StopEpisode(Exception):
    pass


class PlannerBudget(StopEpisode):
    pass


class Recover(Exception):
    def __init__(self, actions):
        self.actions = actions


COMPOSITE = {'pull_block_closer', 'vertical_grasp', 'small_end_grasp', 'wait_stable'}


def validate_recovery_actions(actions):
    """Validate whole recovery plan, including existing bounded composite skills."""
    if type(actions) is not list or not 1 <= len(actions) <= 8:
        raise ValueError('invalid recovery sequence length')
    basics = []
    for action in actions:
        if type(action) is not dict or type(action.get('skill')) is not str:
            raise ValueError('invalid action')
        name = action['skill']
        if name not in COMPOSITE:
            basics.append(action)
            continue
        if basics:
            validate_actions(basics)
            basics = []
        if name == 'wait_stable':
            if set(action) != {'skill'}: raise ValueError('invalid wait parameters')
        elif name == 'pull_block_closer':
            if (set(action) != {'skill','target','distance_m'} or action['target'] != 'current_target'
                or type(action['distance_m']) not in (int, float)
                or not 0.04 <= action['distance_m'] <= 0.12):
                raise ValueError('invalid pull parameters')
        elif set(action) != {'skill','target'} or action['target'] != 'current_target':
            raise ValueError('invalid target')
    if basics:
        validate_actions(basics)
    return [dict(action) for action in actions]


def parse_decision(raw):
    """Reject unknown fields and invalid structured actions before movement."""
    obj = json.loads(raw)
    if type(obj) is not dict or set(obj) != {'status', 'evidence', 'actions', 'resume'}:
        raise ValueError('invalid model response schema')
    if obj['status'] not in ('success', 'failed', 'uncertain'):
        raise ValueError('invalid status')
    if type(obj['evidence']) is not str or len(obj['evidence']) > 1000:
        raise ValueError('invalid evidence')
    if obj['resume'] not in ('continue', 'retry_stage', 'next_stage', 'stop'):
        raise ValueError('invalid resume')
    if obj['status'] == 'uncertain' and obj['resume'] not in ('continue', 'stop'):
        raise ValueError('uncertain requires explicit continue or stop')
    if type(obj['actions']) is not list:
        raise ValueError('invalid actions')
    if obj['status'] == 'failed':
        validate_recovery_actions(obj['actions'])
    elif obj['actions']:
        raise ValueError('actions only allowed for failure')
    return obj


SYSTEM = '''你是机器人任务的视觉监测器，只能依据当前RGB图像、公开动作名称、阶段描述和历史判断。\n任务：双臂将红色长方块交接并放到蓝色目标区。图像来自初始观察或一个动作完成时，仿真暂停。初始观察时判断方块是否适合常规抓取，明显横躺可报告 failed 并选择恢复技能。\n判断上一个动作的可见状态而不是猜测物理原因；看不清或无法验证时必须 uncertain，绝不能把不确定记为成功。\n只输出JSON，字段严格为 status (success/failed/uncertain), evidence (字符串), actions (数组), resume (continue/retry_stage/next_stage/stop)。\n对于 uncertain，只可在不需要假定上一动作物理成功、也不需要假定抓稳或物体稳定时选择 resume=continue；否则选择 stop。\n模拟环境中的抓取准备与接近动作，如果仅因RGB无法确定精确对准、没有看到明确碰撞或推倒，可以选择 uncertain 和 continue 执行后续动作、再观察；这不意味着已经确认成功。若明显碰撞或推倒，则报告 failed。\n初始 grasp 阶段正常闭爪后看不清是否抓稳，也可选 continue 执行接下来的原定 lift，把抬起当作视觉探测，绝不假定已经抓稳；如果闭爪出现明确危险或失败，应停止或恢复。抬起完成后必须检查新RGB；若仍 uncertain 必须 stop，不能继续交接。交接或恢复中的闭爪不允许用此探测例外。恢复序列后的复查如 uncertain 必须 stop。\n只有failed时给恢复动作，actions为1到8个白名单技能对象：open_gripper, return_to_start, close_gripper, wait_stable；\nmove_to_pregrasp、move_to_grasp、lift、vertical_grasp、small_end_grasp 必须有 target: current_target，前两个必须相邻成对。\npull_block_closer 需要 target: current_target 和 distance_m（0.04至0.12之间）。\n拉动后检查图像并优先尝试正上方或小端面抓取；若两类候选收到 no_feasible_plan，可再次拉近并检查，受预算约束。\n没有合适动作时输出 uncertain、空数组。恢复动作全部完成后重新检查图像，再明确给 retry_stage 或 next_stage 或 stop；其他情形 resume 用 continue 或 stop。\n不要根据隐藏真值推测，不能输出坐标、内部对象名、可执行代码或白名单之外的技能。'''


def call_model(image_path, stage, label, history, check_resume=False, camera='head_camera'):
    key = os.environ.get('DEEPSEEK_API_KEY')
    if not key:
        raise StopEpisode('missing_api_key')
    b64 = base64.b64encode(image_path.read_bytes()).decode('ascii')
    text = json.dumps({'stage': stage, 'camera':camera, 'last_action': label,
                       'legal_action_history': history[-20:],
                       'recovery_completed_choose_resume': check_resume}, ensure_ascii=False)
    body = {'model': 'deepseek-flash', 'response_format': {'type': 'json_object'},
            'thinking': {'type':'disabled'},
            'temperature': 0, 'max_tokens': 600,
            'messages': [{'role':'system','content':SYSTEM},
                         {'role':'user','content':[{'type':'text','text':text},
                          {'type':'image_url','image_url':{'url':'data:image/png;base64,' + b64}}]}]}
    req = urllib.request.Request('https://api.deepseek.com/chat/completions',
        data=json.dumps(body, ensure_ascii=False).encode(),
        headers={'Content-Type':'application/json', 'Authorization':'Bearer ' + key})
    try:
        with urllib.request.urlopen(req, timeout=90) as response:
            payload = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        raise StopEpisode('api_http_' + str(exc.code)) from None
    except Exception:
        raise StopEpisode('api_transport_error') from None
    try:
        return parse_decision(payload['choices'][0]['message']['content']), payload.get('usage', {})
    except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError):
        raise StopEpisode('invalid_model_response') from None


def public_action(left, right):
    parts = []
    for arm, action in (('left', left), ('right', right)):
        if action is None:
            continue
        if action.action == 'move':
            parts.append(arm + '_arm_move')
        else:
            parts.append(arm + ('_gripper_open' if action.target_gripper_pos > 0.5 else '_gripper_close'))
    return '+'.join(parts) or 'no_op'


def action_intent(stage, call_index, atomic_index, recovery_skill=None, action_type=None):
    """Public commanded intent, derived only from the requested action order."""
    if recovery_skill in ('pull_block_closer', 'vertical_grasp', 'small_end_grasp') and action_type:
        goal = {'pull_block_closer':'拉近', 'vertical_grasp':'上方抓取', 'small_end_grasp':'小端面抓取'}[recovery_skill]
        if 'gripper_open' in action_type:
            return '张开夹爪，为' + goal + '作准备'
        if 'gripper_close' in action_type:
            return '闭合夹爪，执行' + goal + '过程中的一步'
        return '移动机械臂，执行' + goal + '过程中的一步；整个技能可能尚未完成'
    if recovery_skill:
        return {'open_gripper':'张开夹爪', 'return_to_start':'机械臂退回起始位置',
                'move_to_pregrasp':'移动到目标的抓取准备位置',
                'move_to_grasp':'向目标抓取位置接近', 'close_gripper':'闭合夹爪',
                'lift':'尝试向上抬起目标', 'pull_block_closer':'尝试向机器人方向拉动目标',
                'vertical_grasp':'尝试从上方抓取目标', 'small_end_grasp':'尝试从小端面抓取目标',
                'wait_stable':'等待方块稳定'}.get(recovery_skill, '执行恢复动作')
    if stage == 'grasp':
        return ('移动到抓取准备位置', '向方块抓取位置接近', '闭合夹爪')[min(atomic_index, 2)]
    if stage == 'lift': return '向上抬起抓取臂，作为抓持视觉探测；不预设已经抓稳'
    if stage == 'handover':
        return ('将持物臂移动到交接区域', '接手臂接近并抓取方块',
                '原抓取臂张开夹爪', '原抓取臂退出交接区域')[min(call_index, 3)]
    if stage == 'place': return '原抓取臂退回，同时接手臂向目标区放置方块'
    return '执行任务动作'


def disturb_initial_block(task, actor, scene):
    """Lay the block on the table before the first observation."""
    import math
    import sapien
    before = actor.get_pose()
    original = {'position':before.p.tolist(), 'quaternion_wxyz':before.q.tolist()}
    actor.actor.set_pose(sapien.Pose([-0.15, float(before.p[1]), 0.77 + task.table_z_bias],
                                     [math.sqrt(0.5), 0, math.sqrt(0.5), 0]))
    body = actor.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
    body.set_linear_velocity([0, 0, 0])
    body.set_angular_velocity([0, 0, 0])
    for _ in range(150):
        scene.step()
    after = actor.get_pose()
    return {'type':'initial_horizontal_block', 'settle_steps':150, 'original_pose':original,
            'position':after.p.tolist(), 'quaternion_wxyz':after.q.tolist()}


def run(seed, model=call_model, output_root=None, camera='head_camera', initial_disturbance=False):
    if camera not in ('head_camera', 'left_camera', 'right_camera'):
        raise ValueError('invalid camera')
    global expert, validation, VideoScene
    if expert is None or validation is None or VideoScene is None:
        import handover_stages as expert
        import validate_recovery as validation
        from record_failure_cases import VideoScene
    out = (Path(output_root) if output_root is not None else ROOT) / ('seed_' + str(seed))
    out.mkdir(parents=True, exist_ok=False)
    record = {'seed':seed, 'task':'handover_block', 'camera':camera, 'limits':LIMITS.copy(),
              'purpose':'development; evaluator-only diagnostics', 'stages':[],
              'model_calls':0, 'planner_calls':0, 'recoveries':0,
              'reset_during_episode':False, 'observations':[], 'recovery_diagnostics':[]}
    history = []
    task = scene = None
    t0 = time.monotonic()
    stage_name = 'setup'
    try:
        task = validation.setup('handover_block', seed, out)
        actor, arm = validation.get_actor_arm('handover_block', task)
        for method in ('left_plan_path', 'right_plan_path', 'left_plan_multi_path', 'right_plan_multi_path'):
            original = getattr(task.robot, method)
            def bounded(*args, _fn=original, **kwargs):
                if record['planner_calls'] >= LIMITS['planner_calls']:
                    raise PlannerBudget('planner_budget_exhausted')
                record['planner_calls'] += 1
                return _fn(*args, **kwargs)
            setattr(task.robot, method, bounded)
        scene = VideoScene(task.scene, task, out / 'raw.mp4')
        scene.budget = LIMITS['physics_steps']
        task.scene = scene
        if initial_disturbance:
            record['disturbance'] = disturb_initial_block(task, actor, scene)
        scene.capture()

        def observe(label, resume_check=False):
            if record['model_calls'] >= LIMITS['model_calls']:
                raise StopEpisode('model_budget_exhausted')
            index = len(record['observations']) + 1
            image = out / f'rgb_{index:03d}.png'
            Image.fromarray(task.get_obs()['observation'][camera]['rgb']).save(image)
            record['model_calls'] += 1
            start = time.monotonic()
            decision, usage = model(image, stage_name, label, list(history), resume_check, camera)
            item = {'image':image.name, 'camera':camera, 'physics_step':scene.steps, 'stage':stage_name,
                    'action':label, 'decision':decision, 'usage':usage,
                    'elapsed_seconds':round(time.monotonic()-start, 3)}
            record['observations'].append(item)
            (out / 'observations.json').write_text(json.dumps(record['observations'], ensure_ascii=False, indent=2)+'\n')
            # Never submit the identical frozen image again as new evidence.
            if decision['status'] == 'uncertain' and (resume_check or decision['resume'] != 'continue'):
                raise StopEpisode('uncertain_on_recovery_review' if resume_check else 'uncertain_model_stop')
            return decision

        original_move = task.move
        action_context = {'stage_call':0, 'recovery_skill':None}
        def inspect_decision(label):
            history.append({'stage':stage_name, 'action':label})
            decision = observe(label)
            history[-1]['monitor_status'] = decision['status']
            # A nominal first grasp may be followed by the planned lift as a
            # visual probe; unknown recovery/transfer grasps may not. Unknown
            # nominal lift cannot justify handover or placement.
            kind = label.get('type', '') if isinstance(label, dict) else ''
            if decision['status'] == 'uncertain' and (
                ('gripper_close' in kind and action_context['recovery_skill'] != 'pull_block_closer'
                 and not (stage_name == 'grasp' and action_context['recovery_skill'] is None))
                or (stage_name == 'lift' and action_context['recovery_skill'] is None)
            ):
                raise StopEpisode('uncertain_dependent_action')
            if decision['resume'] == 'stop':
                raise StopEpisode('model_requested_stop')
            if decision['status'] == 'failed':
                raise Recover(decision['actions'])

        def monitored_move(first, second=None, save_freq=-1):
            # Preserve simultaneous left/right actions as one atomic action.
            l1 = list(first[1]); l2 = list(second[1]) if second else []
            call_index = action_context['stage_call']
            if action_context['recovery_skill'] is None:
                action_context['stage_call'] += 1
            for atomic_index, (a, b) in enumerate(itertools.zip_longest(l1, l2)):
                if a is None and b is None:
                    continue
                arg1 = (first[0], [a]) if a is not None else (second[0], [b])
                arg2 = (second[0], [b]) if a is not None and b is not None else None
                returned = original_move(arg1, arg2, save_freq=save_freq)
                if returned is not True or not task.plan_success:
                    raise StopEpisode('movement_or_planning_stopped')
                left = a if a is not None and str(first[0]) == 'left' else b if b is not None and str(second[0]) == 'left' else None
                right = a if a is not None and str(first[0]) == 'right' else b if b is not None and str(second[0]) == 'right' else None
                kind = public_action(left, right)
                label = {'type':kind, 'intent':action_intent(
                    stage_name, call_index, atomic_index, action_context['recovery_skill'], kind)}
                inspect_decision(label)
            return True
        task.move = monitored_move
        executor = Executor(task, arm)

        def monitored_wait(*args, **kwargs):
            from recovery_skills import wait_for_block_stability
            result = wait_for_block_stability(*args, **kwargs)
            inspect_decision({'type':'wait_stable', 'intent':'等待方块稳定'})
            return result

        def execute_recovery(action):
            name = action['skill']
            if name not in COMPOSITE:
                executor._execute_one(name)
                return
            from recovery_skills import RecoveryUnavailable, grasp_horizontal_block
            diag = {'skill':name}
            record['recovery_diagnostics'].append(diag)
            try:
                if name == 'wait_stable':
                    monitored_wait(task, diagnostics=diag)
                elif name == 'vertical_grasp':
                    grasp_horizontal_block(task, arm, grasp_mode='vertical_search', diagnostics=diag.setdefault('candidates', []))
                elif name == 'small_end_grasp':
                    from loop_end_skill import end_grasp
                    end_grasp(task, arm, diag)
                elif name == 'pull_block_closer':
                    import recovery_pull_fresh as pull_module
                    old_wait = pull_module.wait_for_block_stability
                    pull_module.wait_for_block_stability = monitored_wait
                    try:
                        pull_module.pull_fresh_block_closer(task, arm, pull_distance=action['distance_m'],
                            diagnostics=diag, progress_is_diagnostic=True)
                    finally:
                        pull_module.wait_for_block_stability = old_wait
            except RecoveryUnavailable as exc:
                allowed = {
                    'No feasible horizontal-block grasp candidate',
                    'No feasible small-end-face pregrasp and approach among finite candidates',
                    'No feasible far-side hook and pull path',
                }
                if str(exc) not in allowed or not task.plan_success:
                    raise StopEpisode('recovery_executor_stopped') from None
                # Motion planning outcome is experimental interface feedback;
                # it is not a task success flag or an object-state measurement.
                label = {'type':'no_feasible_plan', 'intent':action_intent(stage_name, 0, 0, name)}
                history.append({'stage':stage_name, 'action':label})
                decision = observe(label)
                if decision['resume'] == 'stop':
                    raise StopEpisode('model_requested_stop')
                if decision['status'] == 'failed':
                    raise Recover(decision['actions'])
                raise StopEpisode('no_feasible_plan_requires_replanning')
        current = 0
        while current < len(STAGES):
            stage_name = STAGES[current]
            action_context['stage_call'] = 0
            entry = {'name':stage_name, 'start_step':scene.steps}
            record['stages'].append(entry)
            try:
                if initial_disturbance and current == 0:
                    initial_disturbance = False
                    inspect_decision({'type':'initial_observation', 'intent':'观察初始场景，判断是否可以开始抓取'})
                dict(expert.STAGES)[stage_name](task, arm, arm.opposite)
                entry['returned'] = True
                current += 1
            except Recover as failure:
                entry['returned'] = False
                pending = failure.actions
                while True:
                    if record['recoveries'] >= LIMITS['recoveries']:
                        raise StopEpisode('recovery_budget_exhausted')
                    record['recoveries'] += 1
                    pending = validate_recovery_actions(pending)
                    executor.pending_grasp = None
                    try:
                        for action in pending:
                            action_context['recovery_skill'] = action['skill']
                            try:
                                execute_recovery(action)
                            finally:
                                action_context['recovery_skill'] = None
                        executor.pending_grasp = None
                    except Recover as replacement:
                        executor.pending_grasp = None
                        pending = replacement.actions
                        continue
                    followup = observe('recovery_sequence_completed', resume_check=True)
                    if followup['resume'] == 'stop':
                        raise StopEpisode('model_requested_stop')
                    if followup['status'] == 'failed':
                        pending = followup['actions']
                        continue
                    if followup['resume'] == 'next_stage':
                        current += 1
                    elif followup['resume'] != 'retry_stage':
                        raise StopEpisode('resume_not_authorized_by_model')
                    break
            finally:
                entry['end_step'] = scene.steps
        record['stop_reason'] = 'stages_completed'
    except BudgetExceeded:
        record['stop_reason'] = 'physics_budget_exhausted'
    except StopEpisode as exc:
        record['stop_reason'] = str(exc)
    except Exception as exc:
        record['stop_reason'] = 'executor_exception'
        record['error'] = type(exc).__name__ + ': ' + str(exc)
        record['traceback'] = traceback.format_exc()
    finally:
        record['wall_seconds'] = round(time.monotonic()-t0, 3)
        if task is not None:
            try:
                record['task_success'] = bool(task.check_success())
            except Exception:
                record['task_success'] = None
        if scene is not None:
            record['physics_steps'] = scene.steps
            scene.close_video()
            task.scene = scene.scene
        if task is not None:
            task.close_env()
        raw_video = out / 'raw.mp4'
        if raw_video.exists():
            try:
                subprocess.run(['ffmpeg','-y','-loglevel','error','-i',str(raw_video),
                    '-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',
                    str(out / 'episode.mp4')], check=True, timeout=90)
                record['video'] = 'episode.mp4'
            except Exception:
                record['video_error'] = 'transcode_failed_raw_preserved'
        (out / 'evaluator.json').write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n')
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seeds', nargs='+', type=int, default=[10,11,12,13,14])
    p.add_argument('--camera', choices=('head_camera','left_camera','right_camera'), default='head_camera',
                   help='one fixed, already configured RGB camera for every model observation')
    p.add_argument('--output', type=Path, default=ROOT,
                   help='new result directory; individual seed directories must not exist')
    args = p.parse_args()
    if not os.environ.get('DEEPSEEK_API_KEY'):
        p.error('DEEPSEEK_API_KEY must be supplied in the process environment')
    for seed in args.seeds:
        result = run(seed, output_root=args.output, camera=args.camera, initial_disturbance=True)
        print(json.dumps({'seed':seed, 'stop_reason':result['stop_reason'],
                          'task_success':result.get('task_success'),
                          'model_calls':result['model_calls']}, ensure_ascii=False), flush=True)
        if result['stop_reason'].startswith(('api_', 'missing_api', 'invalid_model')):
            break


if __name__ == '__main__':
    main()
