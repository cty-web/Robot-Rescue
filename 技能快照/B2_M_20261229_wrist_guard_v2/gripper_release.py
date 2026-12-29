"""Simulator-only timed gripper drive override, independent of the visual policy."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random


@dataclass(frozen=True)
class ReleaseConfig:
    skill: str
    arm: str
    trigger_step: int | list | None = None
    trigger_ratio: float | None = None
    reference_steps: int | None = None
    opening: float = 1.0
    duration_steps: int = 100
    occurrence: int = 1
    max_triggers: int = 1
    mode: str = 'free'
    seed: int | None = None

    def __post_init__(self):
        if not isinstance(self.skill, str) or not self.skill.strip() or self.arm not in ('left','right'):
            raise ValueError('specify skill and left/right arm')
        for n in (self.duration_steps, self.occurrence, self.max_triggers):
            if type(n) is not int or n < 1:
                raise ValueError('duration_steps, occurrence and max_triggers must be positive integers')
        if self.mode not in ('free', 'held') or (self.mode == 'held' and self.max_triggers != 1):
            raise ValueError('held mode permits one attempt only')
        if type(self.opening) not in (float,int) or not 0 < self.opening <= 1:
            raise ValueError('opening must be in (0,1]')
        if self.seed is not None and type(self.seed) is not int:
            raise ValueError('invalid seed')
        if self.trigger_ratio is not None:
            if (self.trigger_step is not None or type(self.trigger_ratio) not in (float,int)
                    or not 0 <= self.trigger_ratio < 1 or type(self.reference_steps) is not int
                    or self.reference_steps <= 0):
                raise ValueError('use trigger_ratio in [0,1) with positive reference_steps only')
        else:
            bounds = self.trigger_step if isinstance(self.trigger_step,list) else [self.trigger_step]*2
            if (self.reference_steps is not None or len(bounds) != 2
                    or any(type(s) is not int or s < 0 for s in bounds) or bounds[0] > bounds[1]):
                raise ValueError('trigger_step must be a nonnegative integer or [min,max]')

    def offset(self, rng):
        if self.trigger_ratio is not None:
            return int(self.trigger_ratio * self.reference_steps)
        if isinstance(self.trigger_step,list):
            return rng.randint(*self.trigger_step)
        return self.trigger_step


def add_release_argument(parser):
    parser.add_argument('--release-config', type=Path, help='仿真松爪扰动 JSON 文件，默认不注入')


def load_release(path):
    if path is None:
        return None
    return ReleaseConfig(**json.loads(Path(path).read_text(encoding='utf-8')))


class GripperRelease:
    """One instance per episode. Results belong in evaluator logs only."""

    def __init__(self, config, episode_seed):
        self.config = config
        seed = config.seed if config.seed is not None else episode_seed
        self.rng = random.Random(seed)
        self.report = dict(config=asdict(config), seed=seed, triggers=0,
                           status='skill_not_reached', attempts=[])
        self.occurrence = 0
        self.event = None

    def begin(self, task, skill, step):
        c = self.config
        if skill != c.skill:
            return
        self.occurrence += 1
        # A missed opportunity must not silently move to a retry or recovery.
        if not c.occurrence <= self.occurrence < c.occurrence + c.max_triggers:
            return
        self.task = task
        self.event = dict(occurrence=self.occurrence, start_step=step,
                          trigger_step=step+c.offset(self.rng), applied_steps=0,
                          status='step_not_reached', samples=[])
        self.report['attempts'].append(self.event)
        self.report['status'] = 'step_not_reached'

    def _bind(self):
        robot, arm = self.task.robot, self.config.arm
        self.entity = getattr(robot, arm+'_entity')
        self.target = self.task.box if hasattr(self.task, 'box') else self.task.bottle
        self.joints = getattr(robot, arm+'_gripper')
        lo, hi = getattr(robot, arm+'_gripper_scale')
        self.lo, self.width = float(lo), float(hi-lo)
        names = [j.get_name() for j in self.entity.get_active_joints()]
        self.indices = [names.index(j.get_name()) for j, _, _ in self.joints]
        if not self.indices or self.width == 0:
            raise ValueError('missing gripper joints or invalid scale')

    def _sample(self, step):
        q = self.entity.get_qpos()
        positions = [float(q[i]) for i in self.indices]
        opening = [((x-b)/m-self.lo)/self.width for x, (_,m,b) in zip(positions,self.joints) if m]
        contact = self.task.check_actors_contact
        name = self.target.actor.name
        return dict(step=step, finger_qpos=positions, opening=float(sum(opening)/len(opening)),
                    contacts=[bool(contact(name,j.child_link.get_name())) for j,_,_ in self.joints],
                    object_xyz=[float(x) for x in self.target.get_pose().p],
                    table_contact=bool(contact(name,self.task.table.name)))

    def _drive_step(self, advance):
        # Preserve the latest nominal command (including a simultaneous close).
        # Only the physical solver sees the override. Never set qpos or object pose.
        saved = [(j,float(j.get_drive_target()[0]),float(j.get_drive_velocity_target()[0]))
                 for j,_,_ in self.joints]
        try:
            for j,m,b in self.joints:
                j.set_drive_target((self.lo + self.config.opening*self.width)*m + b)
                j.set_drive_velocity_target(0.)
            if not self.event['applied_steps']:
                self.event['nominal_targets'] = [x for _,x,_ in saved]
                self.event['override_targets'] = [float(j.get_drive_target()[0]) for j,_,_ in self.joints]
            advance()
        finally:
            for j,x,v in saved:
                j.set_drive_target(x)
                j.set_drive_velocity_target(v)

    def step(self, step, advance):
        """step counts completed physics steps, advance is the raw scene.step."""
        e = self.event
        if not e or step < e['trigger_step'] or e['status'] == 'not_held':
            return advance()
        elapsed = step - e['trigger_step']
        if elapsed == 0:
            self._bind()
            before = self._sample(step)
            e['samples'].append(before)
            if self.config.mode == 'held' and not all(before['contacts']):
                e['status'] = self.report['status'] = 'not_held'
                return advance()
        if elapsed < self.config.duration_steps:
            self._drive_step(advance)
            if elapsed == 0:
                self.report['triggers'] += 1
                e['status'] = self.report['status'] = 'injected'
            e['applied_steps'] += 1
        else:
            advance()
        if (elapsed+1) % 10 == 0 or elapsed+1 in (1,self.config.duration_steps):
            e['samples'].append(self._sample(step+1))

    def end(self, step):
        e, self.event = self.event, None
        if not e:
            return
        e['end_step'] = step
        if e['applied_steps']:
            e['truncated'] = e['applied_steps'] < self.config.duration_steps
            if e['samples'][-1]['step'] != step:
                e['samples'].append(self._sample(step))
