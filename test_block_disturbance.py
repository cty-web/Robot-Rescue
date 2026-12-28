"""Offline regression cases for the block injection boundary."""
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from block_disturbance import BlockDisturbance
from observation_policy import model_frames


class BlockDisturbanceTest(unittest.TestCase):
    def test_blackout_uses_sample_time_not_request_time(self):
        case = dict(case_id=1, scene_seed=0, group='G2', mask='black_rgb',
                    start_step=500, duration_steps=300)
        with tempfile.TemporaryDirectory() as folder:
            for method, count in [('B2', 0), ('M', 3)]:
                disturbance = BlockDisturbance(case, 0)
                frames = []
                for step in [500, 600, 700, 800]:
                    raw = Path(folder)/f'{step}.png'
                    Image.new('RGB', (4, 3), 'red').save(raw)
                    frames.append(disturbance.sample(step, raw))
                    with Image.open(raw) as source:
                        self.assertEqual(source.getpixel((0, 0)), (255, 0, 0))
                visible = model_frames(frames, method)
                disturbance.sent(visible)
                for frame in visible:
                    with Image.open(frame) as img:
                        self.assertEqual(img.getpixel((0, 0)), (255, 0, 0) if frame == frames[-1] else (0, 0, 0))
                self.assertEqual(disturbance.report['black_frames_sent'], count)

    def test_same_offset_once_per_pair_and_no_retry(self):
        for stage, skill, arm in [('grasp', 'grasp', 'left'), ('handover', 'receiver_closed', 'right')]:
            case = dict(case_id=1, scene_seed=0, group='G3', stage=stage, skill=skill,
                        arm=arm, occurrence=1, world_offset_m=[.03, -.02, 0])
            d = BlockDisturbance(case, 0)
            self.assertIsNone(d.begin('handover_adjust', 'left', 5, False))
            self.assertIs(d.begin(skill, arm, 10, False), d)
            poses = [[0., 0., z, 1., 0., 0., 0.] for z in (.9, .8)]
            for original, shifted in zip(poses, d.shifted(poses)):
                self.assertEqual(shifted, [.03, -.02] + original[2:])
                self.assertEqual(original[:2], [0., 0.])
            d.end(10, 'planning_failed')
            self.assertEqual(d.report['triggers'], 0)
            self.assertIsNone(d.begin(skill, arm, 20, True))
            self.assertIsNone(d.begin(skill, arm, 30, False))

    def test_invalid_or_stacked_offset_fails_closed(self):
        case = dict(case_id=1, scene_seed=0, group='G3', stage='grasp', skill='grasp',
                    arm='left', occurrence=1, world_offset_m=[.03, 0., 0.])
        for change in [dict(arm='right'), dict(world_offset_m=[0,0,.03]),
                       dict(world_offset_m=[.06,0,0]), dict(mask='black_rgb')]:
            with self.assertRaises(ValueError):
                BlockDisturbance({**case, **change}, 0)
