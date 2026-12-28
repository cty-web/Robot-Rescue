"""Seed-20 development replay: choose a preplanned retreat after restaging."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import transforms3d as t3d
import record_seed20_natural_recovery as harness
from recovery_skills import grasp_horizontal_block, _move_checked, _move_slowly, RecoveryUnavailable

attempt = int(sys.argv[1])
harness.OUT = harness.expert.ROOT / 'stage_validation' / 'horizontal_grasp' / f'seed20_attempt{attempt}'
if harness.OUT.exists():
    raise SystemExit('Refusing to overwrite existing attempt')
harness.STOP_IF_RECOVERY_LIFT_FAILED = True
harness.HANDOVER_LABEL = '5. RESTAGE - PREFLIGHT RETREAT - HANDOVER'
grasp_diagnostics, bridge_diagnostics = [], []
harness.regrasp_after_miss = lambda task, task_name, arm: grasp_horizontal_block(task, arm, diagnostics=grasp_diagnostics)
original_handover = harness.expert.handover

def bridge(task, arm, other):
    if not task.plan_success or str(arm) != 'left' or str(other) != 'right':
        raise RecoveryUnavailable('planner or arm invalid')
    target = [-0.16, 0.08, 0.74, 0, 1, 0, 0]
    def mark(name):
        pose = task.box.get_pose()
        bridge_diagnostics.append({'step': name, 'position': [float(x) for x in pose.p],
                                   'quaternion_wxyz': [float(x) for x in pose.q],
                                   'planner_success': bool(task.plan_success)})
    mark('before_upright_restage')
    _move_slowly(task, task.place_actor(task.box, target_pose=target, arm_tag=arm, functional_point_id=0,
                  pre_dis=0, dis=0, is_open=True, constrain='free'), 3)
    for _ in range(100): task.scene.step()
    mark('after_upright_restage')
    pose = task.box.get_pose()
    if float(t3d.quaternions.quat2mat(pose.q)[2, 2]) < 0.8 or np.linalg.norm(np.asarray(pose.p[:2])-np.asarray(target[:2])) > 0.08:
        raise RecoveryUnavailable('Object did not settle upright at restaging location')
    # The original 10 cm arm-axis withdrawal is attempted as a planning query;
    # query failures leave task.plan_success untouched and advance no physics.
    candidates = [('world_up_10cm', {'z': .10}), ('world_up_5cm', {'z': .05}),
                  ('arm_5cm', {'z': .05, 'move_axis': 'arm'}), ('arm_10cm', {'z': .10, 'move_axis': 'arm'}),
                  ('arm_5cm', {'z': .05, 'move_axis': 'arm'}),
                  ('arm_2cm', {'z': .02, 'move_axis': 'arm'}),
                  ('world_up_5cm', {'z': .05}), ('world_up_2cm', {'z': .02}),
                  ('world_back_3cm', {'y': -.03}), ('world_left_3cm', {'x': -.03}),
                  ('world_right_3cm', {'x': .03})]
    chosen = None
    for name, kwargs in candidates:
        act = task.move_by_displacement(arm, **kwargs)[1][0]
        plan = task.robot.left_plan_path(act.target_pose, constraint_pose=act.args.get('constraint_pose'))
        bridge_diagnostics.append({'step': 'retreat_preflight', 'candidate': name,
                                   'status': plan.get('status'), 'physics_step': task.scene.total_steps})
        if plan.get('status') == 'Success':
            chosen = (name, plan)
            break
    if chosen is None: raise RecoveryUnavailable('No retreat candidate planned successfully')
    if not task.plan_success: raise RecoveryUnavailable('Planner unavailable before planned withdrawal')
    task.take_dense_action({'left_arm': chosen[1], 'left_gripper': None, 'right_arm': None, 'right_gripper': None})
    bridge_diagnostics.append({'step':'executed_retreat', 'candidate':chosen[0], 'physics_step':task.scene.total_steps})
    mark('after_retreat')
    _move_checked(task, task.back_to_origin(arm))
    _move_checked(task, task.grasp_actor(task.box, arm_tag=arm, pre_grasp_dis=0.07, grasp_dis=0.0,
                                        contact_point_id=[0,1,2,3]))
    before_lift = float(task.box.get_pose().p[2])
    _move_checked(task, task.move_by_displacement(arm, z=0.1))
    mark('after_canonical_regrasp_lift')
    dz = float(task.box.get_pose().p[2]) - before_lift
    bridge_diagnostics.append({'step': 'evaluator_regrasp_lift', 'delta_z_m': dz})
    if dz < 0.05:
        raise RecoveryUnavailable('development evaluator: canonical regrasp failed to lift object 5 cm')
    original_handover(task, arm, other)
    mark('after_original_handover')

harness.expert.handover = bridge
status = harness.main()
path = harness.OUT / 'result.json'
result = json.loads(path.read_text())
result.update(recovery_skill='grasp_horizontal_block', physical_restage=True,
              retreat_strategy='preflight vertical upward retreat first; then bounded alternatives; no failure latch clearing',
              candidate_planning_diagnostics=grasp_diagnostics, handover_diagnostics=bridge_diagnostics,
              recovery_skills_sha256=hashlib.sha256((harness.OUT.parents[1] / 'recovery_skills.py').read_bytes()).hexdigest())
path.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
raise SystemExit(0 if status == 0 and result.get('task_success') is True else 1)
