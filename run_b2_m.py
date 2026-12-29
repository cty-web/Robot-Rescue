"""Run matched B2/M episodes in separate processes with one shared configuration."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from block_disturbance import add_plan_arguments, load_cases
from model_api import add_model_arguments
from gripper_release import add_release_argument, load_release
from observation_policy import METHODS, continuous_monitoring

ROOT = Path(__file__).resolve().parent
SNAPSHOT = ROOT / '技能快照/B2_M_20261229_giver_retreat_v1'


def check_skills():
    for line in (SNAPSHOT/'skills.sha256').read_text().splitlines():
        digest, name = line.split('  ', 1)
        source = ROOT / name
        folder = {'stage_validation': '方块交接', '瓶身摆正': '瓶身摆正'}.get(Path(name).parts[0], '')
        frozen = SNAPSHOT / folder / source.name
        if (hashlib.sha256(source.read_bytes()).hexdigest() != digest
                or hashlib.sha256(frozen.read_bytes()).hexdigest() != digest):
            raise RuntimeError(f'Frozen skill changed: {name}')


def main():
    parser = argparse.ArgumentParser(description='按同一配置逐种子运行 B2 和 M')
    parser.add_argument('--task', choices=['handover_block', 'adjust_bottle'], required=True)
    parser.add_argument('--seeds', type=int, nargs='+', help='有计划时从 case 读取种子')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--boundary-only', action='store_true', help='使用旧版边界观察协议')
    parser.add_argument('--sample-every', type=int, default=100)
    parser.add_argument('--max-steps', type=int, default=20000)
    parser.add_argument('--max-model-calls', type=int)
    parser.add_argument('--max-actions', type=int, default=30, help='瓶身动作预算')
    parser.add_argument('--max-recoveries', type=int, default=3, help='交接恢复预算')
    parser.add_argument('--normal', action='store_true', help='交接任务使用原始场景')
    parser.add_argument('--disturbance-metrics', action='store_true', help='评估盲态扰动检出与类型识别')
    add_model_arguments(parser)
    add_release_argument(parser)
    add_plan_arguments(parser)
    args = parser.parse_args()
    if args.disturbance_metrics and args.boundary_only:
        parser.error('--disturbance-metrics requires periodic observations')
    release = load_release(args.release_config)
    block = args.task == 'handover_block'
    if args.normal and not block:
        parser.error('--normal only applies to handover_block')
    cases = load_cases(args)
    if cases:
        planned = [case['scene_seed'] for case in cases]
        if args.seeds is not None and args.seeds != planned:
            parser.error('--seeds must match the selected cases in plan order')
        args.seeds = planned
    elif not args.seeds:
        parser.error('provide --seeds or --disturbance-plan')
    elif len(set(args.seeds)) != len(args.seeds):
        parser.error('duplicate seed')
    if args.max_model_calls is None:
        args.max_model_calls = 100 if block else 40
    if min(args.max_steps, args.max_model_calls, args.sample_every, args.max_actions) < 1 or args.max_recoveries < 0:
        parser.error('invalid budget or interval')
    script = ROOT / ('stage_validation/multiframe_architecture/run.py' if block else '瓶身摆正/run_model.py')
    shared = [sys.executable, str(script)]
    for field in ('sample_every','max_steps','max_model_calls','model','api_url','api_key_env',
                  'model_timeout','model_max_tokens','model_extra_body'):
        shared.extend(['--'+field.replace('_','-'), str(getattr(args,field))])
    if args.json_mode:
        shared.append('--json-mode')
    if args.disturbance_metrics:
        shared.append('--disturbance-metrics')
    if args.model_adapter:
        shared.extend(['--model-adapter', str(Path(args.model_adapter).resolve())])
    if block:
        shared.extend(['--frames','4','--slip-every','0','--max-recoveries',str(args.max_recoveries)])
        if args.normal:
            shared.append('--normal')
    else:
        shared.extend(['--max-actions',str(args.max_actions)])
    check_skills()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    continuous = {method: continuous_monitoring(method, args.boundary_only) for method in METHODS}
    config = [shared.copy(),continuous]
    if release:
        # Freeze the schedule across independent runs, even if the source is edited.
        spec = out/'release_config.json'
        spec.write_text(json.dumps(vars(release), indent=2)+'\n')
        shared.extend(['--release-config',str(spec)])
        config.append(vars(release))
    if cases:
        spec = out/'disturbance_plan.json'
        frozen_plan = dict(version=1, task=args.task, cases=cases)
        spec.write_text(json.dumps(frozen_plan, ensure_ascii=False, indent=2)+'\n')
        shared.extend(['--disturbance-plan', str(spec)])
        config.append(frozen_plan)
    manifest = dict(task=args.task, seeds=args.seeds, model=args.model, sample_every=args.sample_every,
                    max_steps=args.max_steps, max_model_calls=args.max_model_calls, slip_every=0,
                    camera='head_camera', continuous=continuous, window={'B2':1, 'M':4}, check_every=None if args.boundary_only else 4 * args.sample_every,
                    snapshot=SNAPSHOT.name,
                    config_sha256=hashlib.sha256(json.dumps(config).encode()).hexdigest(), runs=[])
    if block:
        manifest.update(normal=args.normal, max_recoveries=args.max_recoveries)
    else:
        manifest.update(max_actions=args.max_actions)
    if release:
        manifest['gripper_release'] = vars(release)
    if cases:
        manifest.update(disturbance_plan=spec.name, case_ids=[c['case_id'] for c in cases])
    failed = False
    for index, seed in enumerate(args.seeds):
        for method in (METHODS if index % 2 == 0 else METHODS[::-1]):
            check_skills()
            case = cases[index] if cases else None
            parent = out/method
            if case:
                parent = parent/f"case_{case['case_id']:03d}"
            folder = parent/f'seed_{seed}'
            command = shared + ['--method', method, '--seeds' if block else '--seed', str(seed),
                                '--output', str(folder.parent if block else folder)]
            if case:
                command.extend(['--case-id', str(case['case_id'])])
            if not continuous[method]:
                command.append('--boundary-only')
            code = subprocess.run(command, cwd=ROOT/'RoboTwin').returncode
            path = folder/'result.json'
            result = json.loads(path.read_text()) if path.exists() else {}
            stop = result.get('stop_reason')
            failed |= bool(code or not stop or stop in ('executor_error','initialization_or_runner_error'))
            manifest['runs'].append(dict(method=method,seed=seed,continuous=continuous[method],returncode=code,stop_reason=stop,
                                         result=str(path.relative_to(out))))
            if case:
                report = result.get('block_disturbance', {})
                manifest['runs'][-1].update(case_id=case['case_id'], group=case['group'],
                                            disturbance_status=report.get('status', 'missing'),
                                            triggers=report.get('triggers', 0))
                failed |= report.get('case') != case
            if release:
                manifest['runs'][-1]['release_status'] = result.get('gripper_release',{}).get('status','missing')
            if args.disturbance_metrics:
                from disturbance_metrics import read_predictions, score_episode, summarize
                group = case['group'] if case else ('G1' if release else None)
                predictions = read_predictions(folder / 'disturbance_predictions.jsonl')
                manifest['runs'][-1]['disturbance_metrics'] = score_episode(result if not code else {}, predictions, group)
                manifest['disturbance_summary'] = summarize(manifest['runs'])
            (out/'comparison.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
