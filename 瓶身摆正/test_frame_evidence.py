import unittest
from frame_evidence import select_frames, wait_samples


class EvidenceTests(unittest.TestCase):
    def test_duplicate_terminal_time(self):
        samples = [{'step':t} for t in [0,50,100,100]]
        result = select_frames(samples)
        self.assertEqual([i['step'] for i in result],[0,50,100])
        self.assertIs(result[-1],samples[-1])

    def test_wait_uses_relative_time(self):
        self.assertEqual(wait_samples(2988,125),{3030,3071})
        self.assertEqual(wait_samples(20,1),set())
        samples = [{'step':t} for t in [2988,3000,3030,3050,3071,3100,3113]]
        self.assertEqual([i['step'] for i in select_frames(samples)],[2988,3030,3071,3113])

    def test_short_or_failed_skill(self):
        for times in ([3,3],[0,1],[0,1,2]):
            samples=[{'step':t} for t in times]
            self.assertEqual(select_frames(samples),samples)
