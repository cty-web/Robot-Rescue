"""Drive the existing bottle RGB interaction protocol with a configurable VLM."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from model_api import add_model_arguments, client_from_args, image_part
from gripper_release import add_release_argument
from run_interactive import decode_command
from observation_policy import METHODS, PROGRESS_PROMPT, validate_observation

SYSTEM = '''你是瓶身摆正任务的视觉高层。你只看本次观察的 RGB 图像、公开动作及执行反馈，
不能推断仿真真值或评分。多张图按时间排序，只有一张时它是当前帧。技能返回后的末帧有结束标记，
标记只表示动作返回，不代表物理成功。根据可见瓶子和机械爪运动判断；闭爪后不判断抓牢，
抬升后观察瓶子与夹爪、桌面的相对位置。只有一张图时不得虚构前后变化、速度或运动方向。视野遮挡时不要虚构。末次 adjust_to_target 正常结束后，
下一条指令必须含 final_visual_observation:{"obvious_failure":布尔值,"evidence":"画面依据"}；
只要没有明显失败就按约定设 false，遮挡本身不是明显失败。底层错误不能视为成功。
若瓶子掉落且可能滚动，先发送 start_rolling_recovery:true 和证据及 wait 动作；然后每个
等待窗口至少 100 步，依据当前可见证据在下一指令中填 rolling_observation:{"motion":"moving|stationary|uncertain","evidence":"依据"}。
必须连续三个不同等待窗口 stationary 才可恢复抓取；无法确认运动或静止时用 uncertain，不能因仅有一帧就断言静止。不得跳过等待门槛。
只输出一个 JSON 对象，不要代码块。动作格式 {"arm":"left|right","actions":[技能],"evidence":"依据"}。
每次仅执行第一项。grasp、lift、pull_toward_camera、retreat_gripper 均须 target=current_target。
优先张爪状态下 grasp(approach_angle_deg=90)，90°为正上方，0°为水平。
1. 正上方抓取返回后 lift(axis="world",distance_m=0.10)。若 failure_stage=lift 且
failure_reason=planning_failed、未运动且仍在桌面夹持，直接 pull_toward_camera(distance_m=0.14)，
检查仍夹持后重试竖直抬升，不松爪。若抓空、滑脱、执行中断，先重新观察，不能按规划失败拉近。
2. 正上方抓取 pregrasp 或 approach 的 planning_failed 才改用指定斜角抓取（例如75°、60°），
成功后不抬升，直接 pull_toward_camera，然后 retreat_gripper(distance_m=0.10，含松爪)。
横躺接近X轴且斜抓规划也失败时，张爪后可用 dual_finger_hook 或 single_finger_hook(target=current_target,distance_m=0.14)，结束后等待停稳再正抓。
收到 rolling_wait_required 时已自动启动等待，直接 wait，勿重复启动，连续三窗静止后重新90°抓取。
3. 正上方抓取并竖直抬升，观察到瓶子位于夹爪间且已离桌后直接 adjust_to_target。
拉近和退爪仅限桌面，斜抓只用于拉近。相同策略失败不得无限重试。
技能还包括
retract_held（target=current_target, distance_m=0.14，范围0.01至0.20，仅在确认已持瓶离桌时沿世界负Y回撤），
adjust_to_target（target=current_target），open_gripper，close_gripper，return_to_start，wait（steps=125），
move_by（x_m,y_m,z_m，各 -0.2 至 0.2）。根据初始画面选择机械臂。
任务结束输出 {"done":true,"status":"success|failed|uncertain","evidence":"依据"}；
最终动作后的命令必须附 final_visual_observation。无法判断或动作失败时不要虚构成功。'''


def model_request(observation, history, method):
    frames = observation['input_frames']
    validate_observation(method, observation.get('type'), frames)
    public = {k:v for k,v in observation.items() if k not in
              ('input_frames', 'montage', 'marked_final', 'frame_steps')}
    payload = dict(observation=public, history=[] if observation.get('periodic') or method == 'B2' else history[-20:], frame_order='oldest_to_newest')
    content = [{'type':'text', 'text':json.dumps(payload, ensure_ascii=False)}]
    content.extend(image_part(path) for path in frames)
    return [{'role':'system', 'content':SYSTEM + PROGRESS_PROMPT + (
        '\nperiodic=true 时输入为全局定时 RGB，无技能标记，可能跨技能。当前图像对应 physics_step，'
        'end_step 指动作结束。已知掉落等待期间不要重复报告同一次掉落。' if observation.get('periodic') else '')}, {'role':'user', 'content':content}]


def main():
    parser = argparse.ArgumentParser(description='Bottle task with configurable multimodal model')
    parser.add_argument('--boundary-only', action='store_true', help='使用旧版边界观察协议')
    parser.add_argument('--method', choices=METHODS, default='M', help='同频检测，B2 当前帧，M 最近四帧')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sample-every', type=int, default=100)
    parser.add_argument('--max-steps', type=int, default=20000)
    parser.add_argument('--max-actions', type=int, default=30)
    parser.add_argument('--max-model-calls', type=int, default=40)
    parser.add_argument('--disturbance-metrics', action='store_true', help='记录盲态扰动判断')
    add_model_arguments(parser)
    add_release_argument(parser)
    args = parser.parse_args()
    if args.disturbance_metrics and args.boundary_only:
        parser.error('扰动指标仅支持周期 RGB 观察')
    if args.max_model_calls < 1:
        parser.error('--max-model-calls must be positive')
    if args.output.exists():
        parser.error('output directory must not already exist')
    client = client_from_args(args)
    if args.disturbance_metrics:
        from disturbance_probe import DisturbanceProbe
        client = DisturbanceProbe(client, args.output / 'disturbance_predictions.jsonl', args.method, args.sample_every)
    cmd = [sys.executable, '-u', str(Path(__file__).with_name('run_interactive.py')),
           '--seed', str(args.seed), '--method', args.method, '--output', str(args.output.resolve()),
           '--sample-every', str(args.sample_every), '--max-steps', str(args.max_steps),
           '--max-actions', str(args.max_actions)]
    if args.boundary_only:
        cmd.append('--boundary-only')
    if args.release_config:
        cmd.extend(['--release-config',str(args.release_config.resolve())])
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            text=True, bufsize=1)
    history, observation, calls = [], None, 0
    exit_code = 1
    try:
        for line in proc.stdout:
            print(line, end='', flush=True)
            if line.startswith('OBSERVATION '):
                observation = json.loads(line[len('OBSERVATION '):])
            elif line.startswith('INVALID_COMMAND '):
                raise RuntimeError('model command rejected by controller')
            elif line.startswith('WAIT_FOR_JSON'):
                if not observation or calls >= args.max_model_calls:
                    raise RuntimeError('missing observation or model call budget exhausted')
                messages = model_request(observation, history, args.method)
                response, usage = client.complete(messages)
                calls += 1
                if observation.get('type') == 'execution_check':
                    command = json.loads(response)
                    if not isinstance(command,dict) or command.get('status') not in (
                            'running','uncertain','recover','failed','success'):
                        raise ValueError('invalid progress response')
                else:
                    command = decode_command(response)
                    if args.method == 'M':
                        history.append({k: observation[k] for k in
                                        ('type','arm','action','returned','error','failure_stage','failure_reason')
                                        if k in observation})
                with (args.output / 'model_decisions.jsonl').open('a', encoding='utf-8') as f:
                    f.write(json.dumps({'call': calls, 'method': args.method, 'model': args.model,
                                        'type': observation.get('type'), 'step': observation.get('physics_step',observation.get('end_step')),
                                        'frames': [Path(path).name for path in observation['input_frames']],
                                        'command': command, 'usage': usage},
                                       ensure_ascii=False) + '\n')
                proc.stdin.write(json.dumps(command, ensure_ascii=False) + '\n')
                proc.stdin.flush()
            elif line.startswith('RESULT '):
                exit_code = 0
        proc.wait()
        return exit_code if proc.returncode == 0 else 1
    except Exception as exc:
        print(f'MODEL_RUN_ERROR {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        return 1
    finally:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()
        if proc.poll() is None:
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=10)


if __name__ == '__main__':
    sys.exit(main())
