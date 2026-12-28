import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from run_hold_trial import HoldTrial


class HoldTest(unittest.TestCase):
    def test_aborted_hold_restores_both_drives(self):
        joints = [SimpleNamespace(stiffness=1000., damping=200., force_limit=10., drive_mode='force',
                                  set_drive_properties=Mock()) for _ in range(2)]
        robot = SimpleNamespace(left_entity=Mock(get_links=lambda:[Mock(sleeping=False)]),
                                left_gripper=[(j,) for j in joints],
                                get_left_tcp_pose=lambda: [0,0,1,1,0,0,0])
        box = SimpleNamespace(actor=SimpleNamespace(name='box',find_component_by_type=lambda ty: Mock(is_sleeping=False)), config={'scale':[.03,.03,.1]},
                              get_pose=lambda: SimpleNamespace(p=np.array([0.,0.,1.]), q=[1.,0.,0.,0.]))
        task = SimpleNamespace(robot=robot,box=box,table=SimpleNamespace(
            name='table',get_pose=lambda: SimpleNamespace(p=[0.,0.,.74])))
        def contact(n):
            return SimpleNamespace(bodies=[SimpleNamespace(entity=SimpleNamespace(name=name))
                                           for name in ('box',n)],
                                   points=[SimpleNamespace(impulse=[.01,0.,0.])])
        scene = SimpleNamespace(steps=0,step=Mock(side_effect=RuntimeError('stop')),
                                get_contacts=lambda:[contact('fl_link7'),contact('fl_link8')])
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(RuntimeError,'stop'):
                HoldTrial(0,steps=2,settle=0).run(task,scene,'left',Path(d))
            for j in joints:
                self.assertEqual(j.set_drive_properties.call_args_list[0].args[0],500)
                j.set_drive_properties.assert_called_with(1000.,200.,10.,'force')
            scene.get_contacts=lambda:[]
            with self.assertRaisesRegex(RuntimeError,'lift prerequisite'):
                HoldTrial(0).run(task,scene,'left',Path(d))
            self.assertEqual(scene.step.call_count,1)
