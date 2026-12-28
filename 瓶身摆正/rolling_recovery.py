"""High-level observation gate for recovery after a visually detected drop.

The caller must inspect RGB frames and supply motion judgments. No simulator
object pose, velocity, contact or success flag is read by this module.
"""


from frame_evidence import frame_step


def window_has_evidence(event):
    shown = event.get('montage_frames', event.get('frames', []))
    steps = [frame_step(f) for f in shown]
    return (len(steps) >= 3 and all(type(t) is int for t in steps)
            and steps == sorted(set(steps)) and steps[0] == event['start_step']
            and steps[-1] == event['end_step'])


class RollingRecoveryGate:
    def __init__(self, required_still=3, max_windows=12, min_wait_steps=100):
        self.required_still = required_still
        self.max_windows = max_windows
        self.min_wait_steps = min_wait_steps
        self.active = False
        self.still_windows = 0
        self.windows = 0
        self.last_event_index = None

    def start(self):
        if self.active:
            raise ValueError('rolling recovery already active')
        self.active = True
        self.still_windows = 0
        self.windows = 0
        self.last_event_index = None

    def observe(self, observation, last_event):
        if not self.active:
            raise ValueError('rolling recovery is not active')
        if (not isinstance(observation, dict) or set(observation) != {'motion', 'evidence'}
                or observation['motion'] not in ('moving', 'stationary', 'uncertain')
                or not isinstance(observation['evidence'], str) or not observation['evidence'].strip()):
            raise ValueError('rolling_observation requires motion and nonempty visual evidence')
        if (not last_event or last_event.get('action', {}).get('skill') != 'wait'
                or not last_event.get('returned')
                or last_event['end_step'] - last_event['start_step'] < self.min_wait_steps
                or not window_has_evidence(last_event)):
            raise ValueError('motion judgment needs a completed multiframe wait window')
        if self.last_event_index is not None and last_event['index'] <= self.last_event_index:
            raise ValueError('wait window has already been judged')
        self.last_event_index = last_event['index']
        self.windows += 1
        self.still_windows = self.still_windows + 1 if observation['motion'] == 'stationary' else 0

    def check(self, command, last_event):
        """Require a fresh decision for each wait and guard recovery actions."""
        if not self.active:
            if 'rolling_observation' in command:
                raise ValueError('rolling recovery is not active')
            return
        if (last_event and last_event.get('action', {}).get('skill') == 'wait'
                and last_event.get('index') != self.last_event_index):
            if 'rolling_observation' not in command:
                raise ValueError('inspect the last wait frames and provide rolling_observation')
            self.observe(command['rolling_observation'], last_event)
        elif 'rolling_observation' in command:
            self.observe(command['rolling_observation'], last_event)
        if command.get('done'):
            return
        action = command['actions'][0]
        if self.still_windows < self.required_still:
            if self.windows >= self.max_windows:
                raise ValueError('rolling observation budget exhausted; stop the episode')
            if action['skill'] != 'wait' or action.get('steps', 125) < self.min_wait_steps:
                raise ValueError('wait and reobserve until consecutive stationary windows are confirmed')
        elif action['skill'] != 'wait':
            # The current image assessment authorizes a recovery sequence.
            self.active = False

    def snapshot(self):
        return {'active': self.active, 'stationary_windows': self.still_windows,
                'observed_windows': self.windows, 'required_stationary_windows': self.required_still,
                'max_windows': self.max_windows, 'min_wait_steps': self.min_wait_steps}
