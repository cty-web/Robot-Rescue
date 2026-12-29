"""Run the multiframe monitor and controller for one or more seeds."""
import argparse
from pathlib import Path

from high_level import DeepSeekMonitor
from block_disturbance import add_plan_arguments, single_case
from gripper_release import add_release_argument, load_release
from observation_policy import METHODS, continuous_monitoring
from model_api import add_model_arguments, client_from_args


def main():
    parser = argparse.ArgumentParser(description='多帧视觉监测与机器人恢复')
    parser.add_argument('--method', choices=METHODS, default='M', help='同频检测，B2 当前帧，M 最近四帧')
    parser.add_argument('--seeds', type=int, nargs='+', default=[10, 11, 12, 13, 14])
    parser.add_argument('--output', type=Path, default=Path(__file__).parent / 'runs')
    parser.add_argument('--camera', choices=['head_camera', 'left_camera', 'right_camera'], default='head_camera')
    parser.add_argument('--boundary-only', action='store_true', help='只在原有技能边界观察')
    parser.add_argument('--frames', type=int, default=4)
    parser.add_argument('--sample-every', type=int, default=100, help='采样间隔，单位为物理步')
    parser.add_argument('--slip-every', type=int, default=0, help='持物期间每隔多少物理步检测滑移，0 关闭')
    parser.add_argument('--slip-confirmations', type=int, default=2, help='连续滑移确认窗口数')
    parser.add_argument('--max-steps', type=int, default=20000)
    parser.add_argument('--max-model-calls', type=int, default=100)
    parser.add_argument('--max-recoveries', type=int, default=3)
    add_model_arguments(parser)
    add_release_argument(parser)
    add_plan_arguments(parser)
    parser.add_argument('--normal', action='store_true', help='使用未扰动的初始场景')
    parser.add_argument('--disturbance-metrics', action='store_true', help='记录盲态扰动判断')
    parser.add_argument('--scene-a', action='store_true', help='场景A：向高层提供方块长轴与世界X轴的真值夹角')
    parser.add_argument('--continue-on-failure', action='store_true', help='当前种子任务失败后继续下一个种子')
    parser.add_argument('--uncertain-log-only', action='store_true', help='本次运行中不确定时不提出或执行恢复动作')
    args = parser.parse_args()
    if args.disturbance_metrics and (args.boundary_only or args.scene_a or args.slip_every):
        parser.error('扰动指标仅支持周期 RGB 观察')
    case = single_case(args, args.seeds)
    release_config = load_release(args.release_config)
    if args.method == 'B2' and (args.scene_a or args.slip_every):
        parser.error('B2 禁用仿真姿态诊断与执行中滑移检测')
    from controller import run_episode

    client = client_from_args(args)
    for seed in args.seeds:
        episode_client = client
        if args.disturbance_metrics:
            from disturbance_probe import DisturbanceProbe
            episode_client = DisturbanceProbe(client, args.output / f'seed_{seed}' / 'disturbance_predictions.jsonl',
                                               args.method, args.sample_every)
        monitor = DeepSeekMonitor(client=episode_client, model=args.model, uncertain_log_only=args.uncertain_log_only)
        result = run_episode(seed, monitor, args.output, camera=args.camera, method=args.method,
                             continuous=continuous_monitoring(args.method, args.boundary_only) and not args.slip_every,
                             frame_count=args.frames, sample_every=args.sample_every,
                             initial_disturbance=not args.normal, max_steps=args.max_steps,
                             max_model_calls=args.max_model_calls, max_recoveries=args.max_recoveries,
                             slip_every=args.slip_every, slip_confirmations=args.slip_confirmations,
                             scene_a=args.scene_a, release_config=release_config, disturbance_case=case)
        print(f"seed={seed} stop_reason={result['stop_reason']}", flush=True)
        if result['stop_reason'] == 'task_failed' and not args.continue_on_failure:
            break


if __name__ == '__main__':
    main()
