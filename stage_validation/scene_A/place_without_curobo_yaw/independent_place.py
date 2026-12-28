"""Temporary joint-space IK for the place skill; does not call cuRobo."""
import numpy as np
import sapien
import transforms3d as t3d


def _matrix(pose):
    if isinstance(pose, sapien.Pose):
        return pose.to_transformation_matrix()
    pose = np.asarray(pose, dtype=float)
    result = np.eye(4)
    result[:3, :3] = t3d.quaternions.quat2mat(pose[3:])
    result[:3, 3] = pose[:3]
    return result


def install(task, record):
    robot = task.robot
    original = {name: getattr(robot, name) for name in (
        'left_plan_path', 'right_plan_path', 'left_plan_grippers', 'right_plan_grippers')}
    original_get_place_pose = task.get_place_pose
    model = robot.right_entity.create_pinocchio_model()
    entity = robot.right_entity
    active = entity.get_active_joints()
    names = [joint.get_name() for joint in active]
    links = entity.get_links()
    rng = np.random.default_rng(3)
    record['independent_place'] = {'method': 'sapien_pinocchio_ik_and_joint_interpolation',
                                   'collision_check': False, 'plans': []}

    def plan(side, target_pose, **kwargs):
        arm_names = getattr(robot, f'{side}_arm_joints_name')
        indices = [names.index(name) for name in arm_names]
        q0 = np.asarray(kwargs.pop('initial_qpos', entity.get_qpos()), dtype=float).copy()
        limits = np.asarray(entity.get_qlimits(), dtype=float)
        mask = np.zeros(len(q0), dtype=np.int32)
        mask[indices] = 1
        link_name = 'fr_link6' if side == 'right' else 'fl_link6'
        link_index = next(i for i, link in enumerate(links) if link.get_name() == link_name)
        root = _matrix(entity.get_root_pose())
        model.compute_forward_kinematics(q0)
        link_world = root @ _matrix(model.get_link_pose(link_index))
        ee_world = _matrix(getattr(robot, f'get_{side}_ee_pose')())
        link_to_ee = np.linalg.inv(link_world) @ ee_world
        desired_link = np.linalg.inv(root) @ _matrix(target_pose) @ np.linalg.inv(link_to_ee)
        desired = sapien.Pose(desired_link[:3, 3], t3d.quaternions.mat2quat(desired_link[:3, :3]))
        entry = {'arm': side, 'target_ee': np.asarray(target_pose).tolist(),
                 'initial_arm_qpos': q0[indices].tolist(), 'attempts': []}
        record['independent_place']['plans'].append(entry)
        best = None
        for attempt in range(20):
            seed = q0.copy()
            if attempt:
                lower, upper = limits[indices, 0], limits[indices, 1]
                seed[indices] = rng.uniform(lower, upper)
            solution, ok, error = model.compute_inverse_kinematics(
                link_index, desired, initial_qpos=seed, active_qmask=mask,
                eps=1e-4, max_iterations=1200, dt=0.1, damp=1e-4)
            solution = np.asarray(solution)
            inside = bool(np.all(solution[indices] >= limits[indices, 0] - 1e-5)
                          and np.all(solution[indices] <= limits[indices, 1] + 1e-5))
            entry['attempts'].append({'success': bool(ok), 'within_joint_limits': inside,
                                      'error': np.asarray(error).tolist()})
            if ok and inside:
                best = solution
                break
        if best is None:
            entry['status'] = 'IK_FAIL'
            print(f'INDEPENDENT_IK {side} failed after {len(entry["attempts"])} seeds', flush=True)
            return {'status': 'Fail'}
        steps = 650
        t = np.linspace(0.0, 1.0, steps)
        s = 10*t**3 - 15*t**4 + 6*t**5
        positions = q0[indices][None, :] + s[:, None] * (best[indices] - q0[indices])[None, :]
        velocities = np.gradient(positions, 1 / 250, axis=0)
        entry.update(status='Success', solution_arm_qpos=best[indices].tolist(), steps=steps)
        print(f'INDEPENDENT_IK {side} solved using {len(entry["attempts"])} seed(s)', flush=True)
        return {'status': 'Success', 'position': positions, 'velocity': velocities}

    def gripper(now_val, target_val):
        n = 200
        return {'num_step': n, 'per_step': (target_val-now_val)/n,
                'result': np.linspace(now_val, target_val, n)}

    goal = task.target_box.get_functional_point(1, 'pose')
    pivot = np.asarray(goal.p, dtype=float)
    base_options = dict(arm_tag='right', target_pose=goal, functional_point_id=0,
                        constrain='align', pre_dis_axis='fp')
    pre_target = original_get_place_pose(task.box, pre_dis=0.05, **base_options)
    final_target = original_get_place_pose(task.box, pre_dis=0.0, **base_options)
    def turn_pose(pose, angle):
        matrix = _matrix(pose)
        turn = t3d.axangles.axangle2mat([0, 0, 1], angle)
        position = pivot + turn @ (matrix[:3, 3] - pivot)
        return position.tolist() + t3d.quaternions.mat2quat(turn @ matrix[:3, :3]).tolist()
    candidates = [0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180]
    record['independent_place']['yaw_candidates_deg'] = candidates
    chosen = None
    for angle_deg in candidates:
        angle = np.deg2rad(angle_deg)
        pre = plan('right', turn_pose(pre_target, angle))
        if pre['status'] != 'Success':
            continue
        initial = np.asarray(entity.get_qpos(), dtype=float).copy()
        indices = [names.index(name) for name in robot.right_arm_joints_name]
        initial[indices] = pre['position'][-1]
        final = plan('right', turn_pose(final_target, angle), initial_qpos=initial)
        if final['status'] == 'Success':
            chosen = angle
            break
    record['independent_place']['selected_yaw_deg'] = None if chosen is None else float(np.degrees(chosen))
    if chosen is not None:
        def rotated_get_place_pose(*args, **kwargs):
            return turn_pose(original_get_place_pose(*args, **kwargs), chosen)
        task.get_place_pose = rotated_get_place_pose
        print(f'INDEPENDENT_PLACE selected yaw {np.degrees(chosen):.1f} deg', flush=True)
    else:
        print('INDEPENDENT_PLACE no tested yaw has two IK solutions', flush=True)
    robot.left_plan_path = lambda target_pose, **kwargs: plan('left', target_pose, **kwargs)
    robot.right_plan_path = lambda target_pose, **kwargs: plan('right', target_pose, **kwargs)
    robot.left_plan_grippers = gripper
    robot.right_plan_grippers = gripper
    def restore():
        task.get_place_pose = original_get_place_pose
        for name, value in original.items():
            setattr(robot, name, value)
    return restore
