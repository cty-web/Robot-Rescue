"""B1 baseline for adjust_bottle: fixed stages and fixed physics-step budgets.

B1 has no visual high-level and no recovery.  Each stage runs for its fixed
budget; if the skill returns or fails early, the remaining budget is spent
holding the latest controller targets before the next stage starts.  The
scene is the task's ordinary initial scene: no random disturbance and no
gripper release, rolling, or other injected disturbance is used.

The current 瓶身摆正/skills.py (SkillExecutor) is used.  The programme keeps the
task's original fixed sequence (grasp, lift, adjust) and uses the latest
library's default action parameters.  The arm is chosen by the task's existing
qpose_tag rule, as in the fixed and interactive bottle runners.

The available bottle runs did not contain a frozen B1 budget.  The defaults
below follow the archived block-B1 rule: maximum observed duration of each
stage in the available development runs, multiplied by 1.25 and rounded up to
50 physics steps.  Edit STAGE_BUDGETS here if another frozen setting is chosen.

Typical use, after activating the project environment:

    python ../run_b1_bottle.py
    python ../run_b1_bottle.py --seeds 1 2 3 --output ../runs/b1_bottle_test

Running without arguments executes seeds 1-4 and 6-11 in separate processes.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BOTTLE = ROOT / '瓶身摆正'
ROBOTWIN = ROOT / 'RoboTwin'
for path in (ROOT, BOTTLE, ROBOTWIN):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

TASK = 'adjust_bottle'
STAGE_ORDER = ('grasp', 'lift', 'adjust_to_target')
STAGE_BUDGETS = {
    'grasp': 1400,
    'lift': 300,
    'adjust_to_target': 1250,
}
BUDGET_SOURCE = (
    'Maximum observed duration per stage in available bottle development runs, '
    'multiplied by 1.25 and rounded up to 50 physics steps; provisional.'
)
DEFAULT_SEEDS = (1, 2, 3, 4, 6, 7, 8, 9, 10, 11)


class BudgetExceeded(Exception):
    pass


class StageScene:
    """Count physics steps and stop a stage at its fixed budget."""

    def __init__(self, scene):
        self.scene = scene
        self.total_steps = 0
        self.stage_steps = 0
        self.budget = None

    @property
    def steps(self):
        return self.total_steps

    def begin_stage(self, budget):
        self.stage_steps = 0
        self.budget = budget

    def end_stage(self):
        self.budget = None

    def step(self):
        if self.budget is not None and self.stage_steps >= self.budget:
            raise BudgetExceeded()
        self.scene.step()
        self.stage_steps += 1
        self.total_steps += 1

    def __getattr__(self, name):
        return getattr(self.scene, name)


def file_hash(path):
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, 'tolist'):
        return json_safe(value.tolist())
    if hasattr(value, 'item'):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    return str(value)


def capture(task, path):
    from PIL import Image

    task._update_render()
    task.cameras.update_picture()
    rgb = task.cameras.get_rgb()['head_camera']['rgb']
    Image.fromarray(rgb).save(path)


@contextmanager
def record_initial_stability(task, record, allow_unstable):
    """Record the native stability check; optionally let an unstable setup pass."""
    original = task.check_stable
    had_instance_value = 'check_stable' in task.__dict__
    old_instance_value = task.__dict__.get('check_stable')

    def checked():
        stable, unstable_objects = original()
        record['initial_stability'] = {
            'stable': bool(stable),
            'unstable_objects': json_safe(list(unstable_objects or [])),
            'unstable_allowed': bool(allow_unstable),
        }
        return (True if allow_unstable else stable), unstable_objects

    task.check_stable = checked
    try:
        yield
    finally:
        if had_instance_value:
            task.check_stable = old_instance_value
        else:
            del task.check_stable


def setup_task(seed, out, record, allow_unstable):
    import random
    import yaml
    from envs.adjust_bottle import adjust_bottle

    cfg = yaml.safe_load((ROBOTWIN / 'env_cfg/task_config/demo_clean.yml').read_text())
    robot_dir = ROBOTWIN / 'assets/embodiments/aloha-agilex'
    robot_cfg = yaml.safe_load((robot_dir / 'config.yml').read_text())
    cfg.update(
        task_name='adjust_bottle',
        task_config='interactive_bottle',
        left_robot_file=str(robot_dir),
        right_robot_file=str(robot_dir),
        left_embodiment_config=robot_cfg,
        right_embodiment_config=robot_cfg,
        dual_arm_embodied=True,
        render_freq=0,
        collect_data=False,
        save_data=False,
        need_plan=True,
        save_path=str(out),
    )
    random.seed(seed)
    task = adjust_bottle()
    try:
        with record_initial_stability(task, record, allow_unstable):
            task.setup_demo(now_ep_num=0, seed=seed, **cfg)
    except Exception:
        try:
            task.close_env()
        except Exception:
            pass
        raise
    return task


def run_seed(seed, output_root, budgets, allow_unstable=False):
    """Run one B1 bottle episode in the current process."""
    from envs.utils import ArmTag
    from skills import RecoveryFailure, SkillExecutor

    output_root = Path(output_root).resolve()
    out = output_root / f'seed_{seed}'
    out.mkdir(parents=True, exist_ok=False)
    record = {
        'task': TASK,
        'method': 'B1',
        'seed': seed,
        'stop_reason': 'initialization_or_runner_error',
        'high_level': 'none: fixed stage order and fixed stage budgets',
        'vision_judgment_performed': False,
        'high_level_calls': 0,
        'random_disturbance': False,
        'allow_unstable_init': bool(allow_unstable),
        'program': 'fixed_stage_budgets',
        'stage_order': list(STAGE_ORDER),
        'stage_budgets_physics_steps': dict(budgets),
        'stage_budget_total_physics_steps': sum(budgets.values()),
        'budget_source': BUDGET_SOURCE,
        'skills_sha256': file_hash(BOTTLE / 'skills.py'),
        'run_interactive_sha256': file_hash(BOTTLE / 'run_interactive.py'),
        'stages': [],
        'uses_simulator_state': True,
        'initialization_steps': None,
        'physics_steps': None,
    }
    task = scene = executor = None
    started = time.monotonic()
    try:
        task = setup_task(seed, out, record, allow_unstable)
        arm = ArmTag('right' if task.qpose_tag == 1 else 'left')
        record['arm'] = str(arm)
        record['qpose_tag'] = json_safe(task.qpose_tag)
        record['initial_bottle_position'] = [
            float(x) for x in task.bottle.get_pose().p
        ]
        scene = StageScene(task.scene)
        task.scene = scene
        executor = SkillExecutor(
            task, arm, interrupt_exceptions=(BudgetExceeded,)
        )
        try:
            capture(task, out / '00_initial.png')
            record['initial_snapshot'] = '00_initial.png'
        except Exception as exc:
            record['initial_snapshot_error'] = f'{type(exc).__name__}: {exc}'

        for index, name in enumerate(STAGE_ORDER, 1):
            budget = budgets[name]
            entry = {
                'stage': name,
                'budget_steps': budget,
                'signal_driven': False,
                'actions': [],
            }
            stage_start = scene.total_steps
            task.plan_success = True
            scene.begin_stage(budget)
            try:
                if name == 'grasp':
                    actions = [{'skill': 'grasp', 'target': 'current_target'}]
                elif name == 'lift':
                    actions = [{'skill': 'lift', 'target': 'current_target'}]
                elif name == 'adjust_to_target':
                    actions = [{'skill': 'adjust_to_target',
                                'target': 'current_target'}]
                else:
                    raise ValueError(f'unknown B1 stage: {name}')
                for action in actions:
                    entry['actions'].append(dict(action))
                    executor.execute(action)
                entry['executor_status'] = 'returned'
            except BudgetExceeded:
                entry['executor_status'] = 'budget_exhausted'
            except RecoveryFailure as exc:
                entry['executor_status'] = 'executor_failed'
                entry['failure_stage'] = exc.stage
                entry['failure_reason'] = exc.reason
                entry['error'] = f'{type(exc).__name__}: {exc}'
                entry['traceback'] = traceback.format_exc()
            except Exception as exc:
                entry['executor_status'] = 'executor_failed'
                entry['error'] = f'{type(exc).__name__}: {exc}'
                entry['traceback'] = traceback.format_exc()
            active_steps = scene.total_steps - stage_start
            entry['active_steps'] = active_steps

            # Fixed transition: spend the rest of the stage budget holding the
            # latest targets, then start the next fixed stage.
            try:
                while scene.stage_steps < budget:
                    scene.step()
            except BudgetExceeded:
                pass
            except Exception as exc:
                entry['fill_error'] = f'{type(exc).__name__}: {exc}'
            scene.end_stage()
            entry['total_steps'] = scene.total_steps - stage_start
            entry['plan_success'] = bool(task.plan_success)
            entry['bottle_position'] = [
                float(x) for x in task.bottle.get_pose().p
            ]
            snapshot = f'{index:02d}_{name}.png'
            try:
                capture(task, out / snapshot)
                entry['snapshot'] = snapshot
            except Exception as exc:
                entry['snapshot_error'] = f'{type(exc).__name__}: {exc}'
            record['stages'].append(entry)
            print(
                f"seed={seed} stage={name} status={entry['executor_status']} "
                f"active_steps={active_steps} plan_success={entry['plan_success']}",
                flush=True,
            )

        record['task_success'] = bool(task.check_success())
        record['evaluation'] = {'task_success': record['task_success']}
        record['stop_reason'] = 'stages_completed'
        return 0
    except Exception as exc:
        record['stop_reason'] = 'initialization_or_runner_error'
        record['error'] = f'{type(exc).__name__}: {exc}'
        record['traceback'] = traceback.format_exc()
        return 1
    finally:
        record['elapsed_seconds'] = round(time.monotonic() - started, 3)
        if scene is not None:
            record['physics_steps'] = scene.total_steps
        if scene is not None and task is not None:
            try:
                task.scene = scene.scene
            except Exception:
                pass
        if task is not None:
            try:
                task.close_env()
            except Exception as exc:
                record['close_error'] = f'{type(exc).__name__}: {exc}'
        (out / 'result.json').write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + '\n'
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', nargs='+', type=int,
                        help='scene seeds (default: 1-4 and 6-11)')
    parser.add_argument('--output', type=Path,
                        help='new output directory (default: runs/b1_bottle_<timestamp>)')
    parser.add_argument('--allow-unstable-init', action='store_true',
                        help='record the stability check but allow an unstable initial scene')
    parser.add_argument('--_worker-seed', type=int, dest='worker_seed',
                        help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker_seed is not None:
        if args.output is None:
            parser.error('internal worker mode requires --output')
        return run_seed(args.worker_seed, args.output, STAGE_BUDGETS,
                        args.allow_unstable_init)

    seeds = list(DEFAULT_SEEDS if args.seeds is None else args.seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        parser.error('seeds must be a nonempty list without duplicates')
    if args.output is None:
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        root = ROOT / 'runs' / f'b1_bottle_{stamp}'
    else:
        root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)

    summary = {
        'task': TASK,
        'method': 'B1',
        'seeds': seeds,
        'stage_order': list(STAGE_ORDER),
        'stage_budgets_physics_steps': dict(STAGE_BUDGETS),
        'budget_source': BUDGET_SOURCE,
        'high_level': 'none: fixed stage order and fixed stage budgets',
        'vision_judgment_performed': False,
        'random_disturbance': False,
        'allow_unstable_init': bool(args.allow_unstable_init),
        'runner': str(Path(__file__).resolve()),
        'runs': [],
    }
    script = str(Path(__file__).resolve())
    failed = False
    for seed in seeds:
        print(f'B1 bottle seed={seed} started', flush=True)
        started = time.monotonic()
        command = [sys.executable, script, '--_worker-seed', str(seed),
                   '--output', str(root)]
        if args.allow_unstable_init:
            command.append('--allow-unstable-init')
        returncode = subprocess.run(command, cwd=str(ROBOTWIN)).returncode
        result_path = root / f'seed_{seed}' / 'result.json'
        result = {}
        if result_path.exists():
            try:
                result = json.loads(result_path.read_text())
            except Exception as exc:
                result = {'result_read_error': f'{type(exc).__name__}: {exc}'}
        ok = returncode == 0 and result_path.exists()
        failed |= not ok
        summary['runs'].append({
            'seed': seed,
            'returncode': returncode,
            'result': (str(result_path.relative_to(root))
                       if result_path.exists() else None),
            'task_success': result.get('task_success'),
            'stop_reason': result.get('stop_reason'),
            'arm': result.get('arm'),
            'initial_stability': result.get('initial_stability'),
            'physics_steps': result.get('physics_steps'),
            'elapsed_seconds': result.get(
                'elapsed_seconds', round(time.monotonic() - started, 3)),
        })
        (root / 'summary.json').write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + '\n'
        )
        print(f'B1 bottle seed={seed} returncode={returncode} '
              f"task_success={result.get('task_success')}", flush=True)

    successes = sum(item['task_success'] is True for item in summary['runs'])
    summary['task_success_count'] = successes
    summary['attempted_seed_count'] = len(summary['runs'])
    summary['completed_seed_count'] = sum(
        item['stop_reason'] == 'stages_completed' for item in summary['runs']
    )
    (root / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n'
    )
    print(f'B1 bottle finished: {successes}/{len(seeds)} tasks succeeded; '
          f'output={root}', flush=True)
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
