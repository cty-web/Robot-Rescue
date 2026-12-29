"""Matched B2/M clocks. Only the number of RGB images differs."""
from collections import deque

METHODS = ('B2', 'M')
SAMPLE_EVERY = 100
WINDOW = 4
CHECK_EVERY = SAMPLE_EVERY * WINDOW


class PeriodicRGB:
    """Keep global samples separate from video, skill boundaries and review images."""
    def __init__(self, interval=SAMPLE_EVERY):
        if interval < 1:
            raise ValueError('invalid RGB interval')
        self.interval = interval
        self.period = interval * WINDOW
        self.samples = deque(maxlen=WINDOW)
        self.last_check = 0

    def add(self, step, frame):
        if step > 0 and step % self.interval == 0:
            self.samples.append((step, frame))

    def due(self, step):
        return step > self.last_check and step % self.period == 0

    def take(self, step):
        expected = list(range(step - self.period + self.interval, step + 1, self.interval))
        if step != self.last_check + self.period or [t for t, _ in self.samples] != expected:
            raise ValueError('missing, duplicate or off-clock RGB observation')
        self.last_check = step
        return [frame for _, frame in self.samples]


def continuous_monitoring(method, boundary_only=False):
    return method in METHODS and not boundary_only


def validate_observation(method, event, frames):
    if method not in METHODS or not frames:
        raise ValueError('missing observation or unknown method')
    if method == 'B2' and event == 'initial_observation':
        raise ValueError('B2 starts with the baseline grasp')
    if method == 'B2' and len(frames) != 1:
        raise ValueError('B2 requires the current frame only')
    if event == 'execution_check' and method == 'M' and len(frames) != WINDOW:
        raise ValueError('M requires four periodic samples')


def model_frames(candidates, method):
    if method not in METHODS or not candidates:
        raise ValueError('expected B2 or M and a nonempty observation window')
    return list(candidates[-1:] if method == 'B2' else candidates[-WINDOW:])


def action_history(history):
    """Forward executed actions and executor feedback, never earlier visual verdicts."""
    return [{'stage': item['stage'], 'action': item['action']}
            for item in history[-20:]]


PROGRESS_PROMPT = """
当当前观察 type 为 execution_check 时，技能仍在执行。此规则优先于技能结束、交接、等待、放置及掉落规则。
只判断当前技能是否已经明确失败。多图为最近四次等间隔采样，按时间排列，可能跨越技能边界，只有一张图时只依据当前可见状态。
接近尚未到位、尚未闭爪、抬升未完成、计划中的松爪和等待期间的运动都不能单独作为失败证据。
只输出 JSON {"status":"running|uncertain|recover","visible_failure":布尔值,"evidence":"可见依据","actions":[],"resume":"continue"}。
尚未失败用 running，遮挡、看不清或无法确定用 uncertain，两者 visible_failure 均为 false。
仅明确失败时用 recover 和 visible_failure=true，写出具体依据。明确意外掉到桌面时加 failure_reason="dropped"。
控制器将立即停止当前动作。掉落由控制器安排恢复。其他明确失败按本任务的恢复规则处理。
收到 visual_failure 表示执行中检测到明确异常，按失败处理，优先给出可执行的恢复方案。
"""


def confirmed_failure(decision):
    """A nonempty positive verdict is required before cancelling a trajectory."""
    return (decision.get('status') == 'recover' and decision.get('visible_failure') is True
            and isinstance(decision.get('evidence'), str) and bool(decision['evidence'].strip()))


class VisualFailure(Exception):
    def __init__(self, decision):
        super().__init__('visual_failure')
        self.dropped = decision.get('failure_reason') == 'dropped'
