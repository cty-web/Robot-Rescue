"""One normal-mode retry with the previous seed-3 far-horizontal setup."""
import argparse
from pathlib import Path

import numpy as np
import sapien
import transforms3d as t3d

import controller
from high_level import DeepSeekMonitor
from model_api import add_model_arguments, client_from_args


def far_horizontal(task, scene, x=-0.20, y=0.23, yaw_deg=-75.0):
    center = np.array([x, y, 0.77 + task.table_z_bias])
    yaw = np.deg2rad(yaw_deg)
    axis = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    quaternion = t3d.quaternions.mat2quat(np.column_stack((up, np.cross(axis, up), axis)))
    task.box.actor.set_pose(sapien.Pose(center, quaternion))
    body = task.box.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
    body.set_linear_velocity([0, 0, 0])
    body.set_angular_velocity([0, 0, 0])
    scene.capture_video()
    for _ in range(150):
        scene.step()
    return {'type': 'manual_far_horizontal', 'yaw_deg': yaw_deg,
            'initial_position': center.tolist(), 'initial_quaternion_wxyz': quaternion.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    add_model_arguments(parser)
    args = parser.parse_args()
    monitor = DeepSeekMonitor(client=client_from_args(args), model=args.model)
    controller.disturb = far_horizontal
    result = controller.run_episode(3, monitor, args.output, camera='head_camera', scene_a=False)
    print(f"seed=3 stop_reason={result['stop_reason']} output={args.output.resolve() / 'seed_3'}", flush=True)


if __name__ == '__main__':
    main()
