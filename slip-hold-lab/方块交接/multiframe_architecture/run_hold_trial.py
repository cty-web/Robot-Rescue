"""Seeded physical slip calibration. No vision model, recovery or pose edits during hold."""
import argparse
import csv
import json
import sapien
from functools import partial
from pathlib import Path

import numpy as np
from transforms3d.quaternions import quat2mat


class HoldTrial:
    def __init__(self, end, steps=600, settle=150, tail=300):
        if not 0 <= end <= 1000 or steps <= 0 or min(settle, tail) < 0:
            raise ValueError('invalid stiffness or duration')
        self.end, self.steps, self.settle, self.tail = end, steps, settle, tail

    def run(self, task, scene, arm, out):
        side = str(arm)
        joints = [j[0] for j in getattr(task.robot, side + '_gripper')]
        original = [(j.stiffness, j.damping, j.force_limit, j.drive_mode) for j in joints]
        tcp = getattr(task.robot, 'get_' + side + '_tcp_pose')
        table_z = task.table.get_pose().p[2]
        prefix = 'fl' if side == 'left' else 'fr'
        fingers = {prefix + '_link7', prefix + '_link8'}

        def measure():
            box = task.box.get_pose()
            hand = tcp()
            rot = quat2mat(hand[3:])
            local = rot.T @ (box.p - np.array(hand[:3]))
            orientation = rot.T @ quat2mat(box.q)
            gap = box.p[2] - np.abs(quat2mat(box.q)[2]) @ task.box.config['scale'] - table_z
            touching = set()
            for c in scene.get_contacts():
                pair = [b.entity.name for b in c.bodies]
                if task.box.actor.name in pair and any(np.linalg.norm(p.impulse)>1e-7 for p in c.points):
                    touching.add(pair[1-pair.index(task.box.actor.name)])
            return local, orientation, rot, float(gap), len(touching & fingers), task.table.name in touching

        ref, q0, axes, gap, count, on_table = measure()
        if gap < .05 or count != 2 or on_table:
            raise RuntimeError(f'lift prerequisite failed: gap={gap:.4f}, fingers={count}')
        body = task.box.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        root = getattr(task.robot, side + '_entity').get_links()[0]
        start = scene.steps
        rows = []
        try:
            for t in range(1, self.settle + self.steps + self.tail + 1):
                fraction = np.clip((t-self.settle) / self.steps, 0., 1.)
                for joint, (k,d,limit,mode) in zip(joints, original):
                    joint.set_drive_properties(float(k+(self.end-k)*fraction), d, limit, mode)
                # Drive-property changes alone may not wake a resting PhysX island.
                asleep = bool(root.sleeping or body.is_sleeping)
                root.wake_up()
                body.wake_up()
                scene.step()
                pos, q, _, gap, contacts, table = measure()
                delta = axes @ (pos-ref)
                angle = np.degrees(np.arccos(np.clip((np.trace(q @ q0.T)-1)/2, -1., 1.)))
                rows.append(dict(t=t, physics_step=scene.steps, stiffness=joints[0].stiffness,
                                 descent_mm=float(-1000*delta[2]), offset_mm=float(1000*np.linalg.norm(delta)),
                                 rotation_deg=float(angle), gap_mm=gap*1000, contacts=contacts, table=table, asleep_before=asleep,
                                 asleep_after=bool(root.sleeping or body.is_sleeping)))
        finally:
            for j, saved in zip(joints, original):
                j.set_drive_properties(*saved)
            if rows:
                with (out/'hold.csv').open('w', newline='') as f:
                    w=csv.DictWriter(f,fieldnames=rows[0])
                    w.writeheader()
                    w.writerows(rows)
        summary = dict(start_step=start, arm=side, initial_stiffness=original[0][0],
                       end_stiffness=self.end, damping=original[0][1], restored=joints[0].stiffness,
                       baseline_steps=self.settle, ramp_steps=self.steps, tail_steps=self.tail,
                       max_descent_mm=max(r['descent_mm'] for r in rows),
                       max_rotation_deg=max(r['rotation_deg'] for r in rows),
                       first_table_step=next((r['t'] for r in rows if r['table']),None), final=rows[-1])
        (out/'hold.json').write_text(json.dumps(summary, indent=2)+'\n')
        print(json.dumps(summary),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--end',type=float,default=100.)
    parser.add_argument('--steps',type=int,default=600)
    parser.add_argument('--tail',type=int,default=300)
    args=parser.parse_args()
    output=args.output.resolve()
    trial=HoldTrial(args.end,args.steps,tail=args.tail)
    import controller
    from run_far_retry import far_horizontal
    from run_rotation_before_lift_scripted import FeedbackOnlyMonitor
    controller.disturb=partial(far_horizontal,x=-.20,y=.06,yaw_deg=60.)
    result=controller.run_episode(3,FeedbackOnlyMonitor(),output,grasp_contact='nearest',
                                  end_after_lift=True,slip_every=0,max_recoveries=0,hold_trial=trial)
    if result['stop_reason'] != 'stages_completed':
        raise SystemExit(result.get('error',result['stop_reason']))


if __name__=='__main__':
    main()
