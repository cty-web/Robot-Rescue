"""Offline cases and private simulator-side perturbations for handover_block."""
import json
import math
from pathlib import Path
from shutil import copyfile

from generate_block_disturbances import OFFSET, RELEASE
from gripper_release import ReleaseConfig


def add_plan_arguments(parser):
    parser.add_argument('--disturbance-plan', type=Path, help='方块扰动计划 JSON 或单条 case')
    parser.add_argument('--case-id', type=int, help='指定计划中的 case_id')


def validate_case(case):
    if not isinstance(case, dict):
        raise ValueError('expected a block case')
    for key, low in [('case_id', 1), ('scene_seed', 0)]:
        if type(case.get(key)) is not int or case[key] < low:
            raise ValueError('invalid ' + key)
    group = case.get('group')
    for key, owner in [('release_config', 'G1'), ('mask', 'G2'), ('world_offset_m', 'G3')]:
        if key in case and owner != group:
            raise ValueError('only one disturbance per case')
    if group == 'G1':
        config = ReleaseConfig(**case['release_config'])
        if (RELEASE.get(case.get('stage')) != (config.skill, config.arm)
                or config.occurrence != 1 or config.max_triggers != 1 or config.mode != 'held'
                or config.duration_steps != 100 or config.opening != 1
                or type(config.trigger_step) is not int):
            raise ValueError('expected one fixed held release')
    elif group == 'G2':
        if (case.get('mask') != 'black_rgb' or type(case.get('start_step')) is not int
                or case['start_step'] < 1 or type(case.get('duration_steps')) is not int
                or not 150 <= case['duration_steps'] <= 350):
            raise ValueError('invalid blackout interval or mask')
    elif group == 'G3':
        if (OFFSET.get(case.get('stage')) != (case.get('skill'), case.get('arm'))
                or type(case.get('occurrence')) is not int or case['occurrence'] != 1):
            raise ValueError('invalid offset target')
        xyz = case.get('world_offset_m')
        if (not isinstance(xyz, list) or len(xyz) != 3 or xyz[2] != 0
                or any(type(v) not in (float, int) or not math.isfinite(v) for v in xyz)
                or not .02 - 1e-12 <= math.hypot(*xyz[:2]) <= .05 + 1e-12):
            raise ValueError('expected a finite horizontal offset of 2–5 cm')
        if 'angle_rad' in case or 'radius_m' in case:
            r, a = case.get('radius_m'), case.get('angle_rad')
            if any(type(v) not in (float, int) for v in (r, a)):
                raise ValueError('expected numeric radius and angle')
            if not (.02 <= r <= .05 and 0 <= a < math.tau
                    and math.dist(xyz[:2], [r*math.cos(a), r*math.sin(a)]) < 1e-9):
                raise ValueError('offset does not match radius and angle')
    else:
        raise ValueError('unknown disturbance group')
    return case


def load_cases(args):
    if args.disturbance_plan is None:
        if args.case_id is not None:
            raise ValueError('--case-id requires --disturbance-plan')
        return []
    if (args.release_config or getattr(args, 'task', 'handover_block') != 'handover_block'
            or getattr(args, 'boundary_only', False) or getattr(args, 'slip_every', 0)
            or getattr(args, 'scene_a', False)):
        raise ValueError('block plans require periodic RGB-only mode without a separate release')
    data = json.loads(args.disturbance_plan.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('expected a JSON plan or case object')
    if 'cases' in data:
        if data.get('task') != 'handover_block' or data.get('version') != 1:
            raise ValueError('expected handover_block plan v1')
        cases = data['cases']
    else:
        cases = [data]
    by_id = {validate_case(c)['case_id']: c for c in cases}
    if not by_id or len(by_id) != len(cases):
        raise ValueError('empty plan or duplicate case_id')
    if args.case_id is not None:
        if args.case_id not in by_id:
            raise ValueError('case_id not found')
        return [by_id[args.case_id]]
    return cases


def single_case(args, seeds):
    cases = load_cases(args)
    if not cases:
        return None
    if len(cases) != 1 or seeds != [cases[0]['scene_seed']]:
        raise ValueError('select one --case-id and its matching scene seed')
    return cases[0]


class BlockDisturbance:
    """One case per episode. No flags or offsets are passed to the monitor."""
    def __init__(self, case, seed):
        self.case = validate_case(case)
        if case['scene_seed'] != seed:
            raise ValueError('scene seed mismatch')
        self.group = case['group']
        self.report = dict(case=case, status='not_reached', triggers=0)
        self.masked = set()
        if self.group == 'G2':
            self.report.update(masked_samples=[], black_frames_sent=0, affected_requests=0)

    def sample(self, step, raw):
        # Neutral filenames for all cases. Keep evaluator images and video intact.
        dest = raw.parent / 'inputs' / raw.name
        dest.parent.mkdir(exist_ok=True)
        if self.group == 'G2' and 0 <= step - self.case['start_step'] < self.case['duration_steps']:
            from PIL import Image
            with Image.open(raw) as src:
                Image.new('RGB', src.size, 0).save(dest)
            self.masked.add(dest)
            self.report['masked_samples'].append(dict(step=step, raw=raw.name,
                                                       input='inputs/' + dest.name))
        else:
            copyfile(raw, dest)
        return dest

    def sent(self, frames):
        if self.group == 'G2':
            count = sum(f in self.masked for f in frames)
            self.report['black_frames_sent'] += count
            self.report['affected_requests'] += int(count > 0)

    def begin(self, skill, arm, step, recovering):
        if (self.group != 'G3' or skill != self.case['skill']
                or self.report['status'] != 'not_reached'):
            return None
        if recovering or arm != self.case['arm']:
            self.report['status'] = 'skipped_recovery' if recovering else 'arm_mismatch'
            return None
        self.report.update(status='target_reached', start_step=step)
        return self

    def shifted(self, poses):
        if not poses or self.report['status'] != 'target_reached':
            raise ValueError('invalid or repeated target')
        poses = [list(map(float, p)) for p in poses]
        delta = self.case['world_offset_m']
        targets = [[float(v) + d for v, d in zip(p[:3], delta)] + list(p[3:]) for p in poses]
        self.report.update(status='planning', nominal_targets=poses,
                           shifted_targets=targets)
        return targets

    def end(self, step, error):
        self.report.update(end_step=step, error_code=error)
        if self.report['status'] == 'planning':
            self.report['status'] = 'planning_failed' if error == 'planning_failed' else 'not_executed'
        elif self.report['status'] == 'target_reached':
            self.report['status'] = 'nominal_target_unavailable'
        elif self.report['status'] == 'executing':
            self.report['status'] = 'interrupted' if error else 'executed'

    def finish(self, step, release):
        if self.group == 'G1' and release:
            self.report.update(status=release['status'], triggers=release['triggers'])
        if self.group == 'G2' and step >= self.case['start_step']:
            duration = self.case['duration_steps']
            actual = min(duration, step - self.case['start_step'] + 1)
            self.report.update(status='injected', triggers=1, trigger_step=self.case['start_step'],
                               applied_steps=actual,
                               truncated=actual < duration)
