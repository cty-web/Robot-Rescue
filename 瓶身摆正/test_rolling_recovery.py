import unittest

from rolling_recovery import RollingRecoveryGate


def wait_event(index, start=0, end=125, frame_count=4):
    return {'index': index, 'action': {'skill': 'wait'}, 'returned': True,
            'start_step': start, 'end_step': end, 'frames': [{'step': start+(end-start)*i//max(frame_count-1,1)} for i in range(frame_count)]}


class RollingRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.gate = RollingRecoveryGate()
        self.gate.start()
        self.wait = {'actions': [{'skill': 'wait', 'steps': 125}]}
        self.grasp = {'actions': [{'skill': 'grasp', 'target': 'current_target'}]}

    def test_requires_three_distinct_stationary_multiframe_windows(self):
        with self.assertRaises(ValueError):
            self.gate.check(self.grasp, None)
        for index in (1, 2, 3):
            observation = {'rolling_observation': {'motion': 'stationary', 'evidence': '瓶子位置和朝向无明显变化'},
                           **(self.grasp if index == 3 else self.wait)}
            self.gate.check(observation, wait_event(index))
        self.assertFalse(self.gate.active)
        self.assertEqual(self.gate.still_windows, 3)

    def test_motion_or_uncertainty_breaks_consecutive_stillness(self):
        for index, motion in enumerate(('stationary', 'moving', 'stationary', 'uncertain'), 1):
            self.gate.check({**self.wait, 'rolling_observation': {'motion': motion, 'evidence': motion}},
                            wait_event(index))
        self.assertEqual(self.gate.still_windows, 0)

    def test_cannot_reuse_window_or_skip_visual_report(self):
        event = wait_event(1)
        with self.assertRaises(ValueError):
            self.gate.check(self.wait, event)
        obs = {'motion': 'stationary', 'evidence': '无明显变化'}
        self.gate.check({**self.wait, 'rolling_observation': obs}, event)
        with self.assertRaises(ValueError):
            self.gate.check({**self.wait, 'rolling_observation': obs}, event)

    def test_short_or_missing_frames_do_not_prove_stillness(self):
        obs = {'rolling_observation': {'motion': 'stationary', 'evidence': '静止'}, **self.wait}
        for event in (wait_event(1, end=50), wait_event(2, frame_count=1)):
            with self.assertRaises(ValueError):
                self.gate.check(obs, event)

    def test_gate_counts_visible_times(self):
        for times in ([0,125], [0,125,125], [0,80,40,125], [0,30,50]):
            event = dict(wait_event(1), montage_frames=[{'step': t} for t in times])
            with self.assertRaises(ValueError):
                self.gate.observe({'motion':'stationary','evidence':'still'},event)
        self.assertEqual(self.gate.windows,0)

    def test_timeout_only_permits_stopping(self):
        self.gate = RollingRecoveryGate(max_windows=1)
        self.gate.start()
        with self.assertRaises(ValueError):
            self.gate.check({**self.wait, 'rolling_observation': {'motion': 'moving', 'evidence': '位置变化'}},
                            wait_event(1))
        self.gate.check({'done': True}, wait_event(1))


if __name__ == '__main__':
    unittest.main()
