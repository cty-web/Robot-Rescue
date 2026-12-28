"""Generate one shared 20-case handover_block plan offline. No simulator imports."""
import argparse
import json
import math
import random
from pathlib import Path

RELEASE = {
    'lift': ('lift', 'left'),
    'handover': ('handover_adjust', 'left'),
    'place': ('place', 'right'),
}
OFFSET = {'grasp': ('grasp', 'left'), 'handover': ('receiver_closed', 'right')}


def bounds(pair, minimum):
    if not (isinstance(pair, list) and len(pair) == 2
            and all(type(x) is int for x in pair) and minimum <= pair[0] < pair[1]):
        raise ValueError(f'expected integer [start, stop) from {minimum}, got {pair!r}')
    return pair


def generate(reference, plan_seed):
    if len(reference) != 20:
        raise ValueError('provide exactly 20 reference episodes in the desired order')
    rng = random.Random(plan_seed)
    groups = ['G1'] * 7 + ['G2'] * 6 + ['G3'] * 7
    rng.shuffle(groups)
    cases = []
    for index, (ref, group) in enumerate(zip(reference, groups), 1):
        seed = ref['seed']
        if type(seed) is not int or seed < 0:
            raise ValueError('invalid scene seed')
        start, stop = bounds(ref['execution'], 1)
        windows = {stage: bounds(ref['held'][stage], 0) for stage in RELEASE}
        case = dict(case_id=index, scene_seed=seed, group=group, reference=ref)
        if group == 'G1':
            stage = rng.choice(list(RELEASE))
            skill, arm = RELEASE[stage]
            lo, hi = windows[stage]
            ratio = rng.uniform(.25, .75)
            trigger = lo + math.floor((hi - lo) * ratio)
            case.update(stage=stage, ratio=ratio, release_config=dict(
                skill=skill, arm=arm, trigger_step=trigger, duration_steps=100,
                opening=1.0, mode='held', occurrence=1, max_triggers=1))
        elif group == 'G2':
            case.update(start_step=rng.randrange(start, stop),
                        duration_steps=rng.randint(150, 350), mask='black_rgb')
        else:
            stage = rng.choice(list(OFFSET))
            skill, arm = OFFSET[stage]
            radius = rng.uniform(.02, .05)
            theta = rng.random() * math.tau
            case.update(stage=stage, skill=skill, arm=arm, occurrence=1,
                        radius_m=radius, angle_rad=theta,
                        world_offset_m=[radius * math.cos(theta), radius * math.sin(theta), 0.])
        cases.append(case)
    return dict(version=1, task='handover_block', plan_seed=plan_seed,
                methods=['B1', 'B2', 'M'], cases=cases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', required=True, type=Path)
    parser.add_argument('--plan-seed', required=True, type=int)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    plan = generate(json.loads(args.reference.read_text(encoding='utf-8')), args.plan_seed)
    with args.output.open('x', encoding='utf-8') as file:
        json.dump(plan, file, ensure_ascii=False, indent=2)
        file.write('\n')
