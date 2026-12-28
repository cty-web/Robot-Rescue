"""B1 baseline for handover_block: fixed stages and fixed physics-step budgets.

B1 has no visual high-level and no recovery.  Each stage runs for its fixed
budget; if the skill returns or fails early, the remaining budget is spent
holding the latest controller targets before the next stage starts.  The scene
uses RoboTwin's native initial block pose, with no added disturbance
(no gripper release, camera masking or end-effector offset).

The current skills.py (SkillExecutor) is used.  The four stage budgets are the
ones frozen by the earlier B1 prototype; the handover stage also runs the
current skill library's required align_held_x when the horizontal left grasp
needs it.

Typical use, after activating the project environment:

    python ../run_b1_block.py
    python ../run_b1_block.py --seeds 1 2 3 --output ../runs/b1_test

Running without arguments executes seeds 1 through 10 in separate processes.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ARCH = ROOT / 'stage_validation/multiframe_architecture'
ROBOTWIN = ROOT / 'RoboTwin'
for path in (ROOT, ARCH, ROBOTWIN):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

TASK = 'handover_block'
STAGE_ORDER = ('grasp', 'lift', 'handover', 'place')
STAGE_BUDGETS = {
    'grasp': 2450,
    'lift': 500,
    'handover': 2350,
    'place': 1150,
}
DEFAULT_SEEDS = tuple(range(1, 11))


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
    """Make skill diagnostics JSON-serialisable without changing their content."""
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


def run_seed(seed, output_root, budgets):
    """Run one B1 episode in the current process.  Returns a process exit code."""
    import controller
    from envs.utils import ArmTag
    from skills import SkillExecutor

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
        'program': 'fixed_stage_budgets',
        'stage_order': list(STAGE_ORDER),
        'stage_budgets_physics_steps': dict(budgets),
        'stage_budget_total_physics_steps': sum(budgets.values()),
        'skills_sha256': file_hash(ARCH / 'skills.py'),
        'controller_sha256': file_hash(ARCH / 'controller.py'),
        'stages': [],
        'uses_simulator_state': True,
        'initialization_steps': None,
        'physics_steps': None,
    }
    task = scene = executor = None
    started = time.monotonic()
    try:
        task = controller.setup(seed, out)
        record['native_box_position'] = [float(x) for x in task.box.get_pose().p]
        scene = StageScene(task.scene)
        task.scene = scene
        executor = SkillExecutor(task, ArmTag('left'))

        # Keep the task's native, seed-dependent position and orientation.
        pose = task.box.get_pose()
        record['initial_condition'] = {
            'type': 'native_task_pose',
            'position': [float(x) for x in pose.p],
            'quaternion_wxyz': [float(x) for x in pose.q],
        }
        record['initialization_steps'] = scene.total_steps
        record['initial_box_position'] = [float(x) for x in task.box.get_pose().p]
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
            # A failed planning call in the previous stage must not prevent a
            # fresh planning attempt in this stage.
            task.plan_success = True
            scene.begin_stage(budget)
            try:
                if name == 'grasp':
                    actions = [{'skill': 'grasp', 'target': 'current_target'}]
                elif name == 'lift':
                    actions = [{'skill': 'lift', 'target': 'current_target',
                                'distance_m': 0.1}]
                elif name == 'handover':
                    actions = []
                    if getattr(executor, 'horizontal_left_grasp', False):
                        actions.append({'skill': 'align_held_x',
                                        'target': 'current_target'})
                    actions.append({'skill': 'handover'})
                elif name == 'place':
                    actions = [{'skill': 'place'}]
                else:
                    raise ValueError(f'unknown B1 stage: {name}')
                for action in actions:
                    entry['actions'].append(dict(action))
                    executor.execute(action)
                entry['executor_status'] = 'returned'
            except BudgetExceeded:
                entry['executor_status'] = 'budget_exhausted'
            except Exception as exc:
                entry['executor_status'] = 'executor_failed'
                entry['error'] = f'{type(exc).__name__}: {exc}'
                entry['traceback'] = traceback.format_exc()
            active_steps = scene.total_steps - stage_start
            entry['active_steps'] = active_steps

            # Fixed transition: spend the rest of this stage's budget while
            # holding the last controller targets, then move to the next stage.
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
            entry['box_position'] = [float(x) for x in task.box.get_pose().p]
            entry['horizontal_left_grasp'] = bool(
                getattr(executor, 'horizontal_left_grasp', False))
            entry['handover_ready'] = bool(getattr(executor, 'handover_ready', False))
            diagnostics = {}
            if name == 'grasp':
                diagnostics['grasp_search'] = getattr(
                    executor, 'grasp_search_diagnostics', None)
            elif name == 'handover':
                diagnostics['handover_adjustment'] = getattr(
                    executor, 'handover_adjust_diagnostics', None)
                diagnostics['handover_transfer'] = getattr(
                    executor, 'handover_transfer_diagnostics', None)
                diagnostics['x_alignment'] = getattr(
                    executor, 'x_alignment_diagnostics', None)
            elif name == 'place':
                diagnostics['place_planning'] = getattr(
                    executor, 'place_diagnostics', None)
            if any(value is not None for value in diagnostics.values()):
                entry['diagnostics'] = json_safe(diagnostics)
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
            json.dumps(record, ensure_ascii=False, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', nargs='+', type=int,
                        help='scene seeds (default: 1 through 10)')
    parser.add_argument('--output', type=Path,
                        help='new output directory (default: runs/b1_block_<timestamp>)')
    parser.add_argument('--_worker-seed', type=int, dest='worker_seed',
                        help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker_seed is not None:
        if args.output is None:
            parser.error('internal worker mode requires --output')
        return run_seed(args.worker_seed, args.output, STAGE_BUDGETS)

    seeds = list(DEFAULT_SEEDS if args.seeds is None else args.seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        parser.error('seeds must be a nonempty list without duplicates')
    if args.output is None:
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        root = ROOT / 'runs' / f'b1_block_{stamp}'
    else:
        root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)

    summary = {
        'task': TASK,
        'method': 'B1',
        'seeds': seeds,
        'stage_order': list(STAGE_ORDER),
        'stage_budgets_physics_steps': dict(STAGE_BUDGETS),
        'high_level': 'none: fixed stage order and fixed stage budgets',
        'vision_judgment_performed': False,
        'random_disturbance': False,
        'initial_condition': 'native_task_pose',
        'runner': str(Path(__file__).resolve()),
        'runs': [],
    }
    script = str(Path(__file__).resolve())
    failed = False
    for seed in seeds:
        print(f'B1 block seed={seed} started', flush=True)
        started = time.monotonic()
        command = [sys.executable, script, '--_worker-seed', str(seed),
                   '--output', str(root)]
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
            'result': str(result_path.relative_to(root)) if result_path.exists() else None,
            'task_success': result.get('task_success'),
            'stop_reason': result.get('stop_reason'),
            'physics_steps': result.get('physics_steps'),
            'elapsed_seconds': result.get('elapsed_seconds',
                                         round(time.monotonic() - started, 3)),
        })
        (root / 'summary.json').write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
        print(f'B1 block seed={seed} returncode={returncode} '
              f"task_success={result.get('task_success')}", flush=True)

    successes = sum(item['task_success'] is True for item in summary['runs'])
    summary['task_success_count'] = successes
    summary['completed_seed_count'] = len(seeds)
    (root / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(f'B1 block finished: {successes}/{len(seeds)} tasks succeeded; '
          f'output={root}', flush=True)
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
