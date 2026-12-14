"""Represent the block in cuRobo while the receiving arm plans its approach."""
import numpy as np
import transforms3d as t3d
from curobo.geom.types import WorldConfig


def set_block_obstacle(task, arm, enabled, padding=0.0, block_pose=None):
    robot = task.robot
    if robot.communication_flag:
        raise RuntimeError('dynamic collision world requires local cuRobo planners')
    planner = robot.left_planner if str(arm) == 'left' else robot.right_planner
    origin = planner.robot_origion_pose
    world = {'cuboid': {'table': {'dims': [0.7, 2, 0.04],
        'pose': [float(origin.p[1]), 0.0, 0.74 - float(origin.p[2]), 1, 0, 0, 0]}}}
    if enabled:
        pose = task.box.get_pose() if block_pose is None else block_pose
        base = np.r_[origin.p, origin.q]
        pos, quat = planner._trans_from_world_to_base(base, np.r_[pose.p, pose.q])
        target = t3d.affines.compose(pos, t3d.quaternions.quat2mat(quat), [1, 1, 1])
        bias = t3d.affines.compose(planner.frame_bias, np.eye(3), [1, 1, 1])
        angle = -0.02 if str(arm) == 'left' else -0.01
        rot = t3d.affines.compose([0, 0, 0], t3d.axangles.axangle2mat([0, 0, 1], angle), [1, 1, 1])
        transformed = rot @ bias @ target
        world['cuboid']['block'] = {'dims': [0.06 + 2 * padding, 0.06 + 2 * padding, 0.2 + 2 * padding],
            'pose': transformed[:3, 3].tolist() + t3d.quaternions.mat2quat(transformed[:3, :3]).tolist()}
    config = WorldConfig.from_dict(world)
    planner.motion_gen.update_world(config)
    planner.motion_gen_batch.update_world(config)


def arm_clearance(robot, moving, positions, fixed):
    """Minimum sphere gap over each commanded joint sample, in the shared base frame."""
    from dataclasses import fields
    from curobo.cuda_robot_model.cuda_robot_model import CudaRobotModel, CudaRobotModelConfig

    def spheres(side, q):
        planner = getattr(robot, side + '_planner')
        # Use separate FK buffers so variable batch sizes cannot disturb CUDA graphs.
        if not hasattr(planner, '_handover_fk'):
            src = planner.motion_gen.kinematics
            cfg = CudaRobotModelConfig(**{f.name: getattr(src, f.name)
                                         for f in fields(CudaRobotModelConfig) if f.init})
            planner._handover_fk = CudaRobotModel(cfg)
        model = planner._handover_fk
        joints = model.tensor_args.to_device(np.ascontiguousarray(q, dtype=np.float32))
        data = model.get_state(joints).get_link_spheres().detach().cpu().numpy()
        data = data[:, data[0, :, 3] > 0]
        # Inverse of the ALOHA world-to-planner correction in set_block_obstacle.
        angle = .02 if side == 'left' else .01
        rot = t3d.axangles.axangle2mat([0, 0, 1], angle)
        return data[:, :, :3] @ rot.T - planner.frame_bias, data[0, :, 3]

    stationary = 'right' if moving == 'left' else 'left'
    a, ra = spheres(moving, np.asarray(positions))
    b, rb = spheres(stationary, np.asarray(fixed)[None, :])
    radii = ra[:, None] + rb
    return min(float(np.min(np.linalg.norm(chunk[:, :, None] - b[:, None], axis=-1) - radii))
               for chunk in np.array_split(a, max(1, len(a) // 64)))
