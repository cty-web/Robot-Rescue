"""Rigid relative-pose checks, generated with DeepSeek and locally reviewed."""
import numpy as np
from transforms3d.quaternions import quat2mat


def _validate_pose(position, quaternion):
    position = np.asarray(position, dtype=float)
    quaternion = np.asarray(quaternion, dtype=float)
    if position.shape != (3,) or not np.all(np.isfinite(position)):
        raise ValueError("position must contain three finite values")
    if quaternion.shape != (4,) or not np.all(np.isfinite(quaternion)):
        raise ValueError("quaternion must contain four finite values")
    norm = np.linalg.norm(quaternion)
    if norm == 0.0 or not np.isfinite(norm):
        raise ValueError("quaternion must have a finite nonzero norm")
    return position, quaternion / norm


def _make_transform(position, quaternion):
    transform = np.eye(4, dtype=float)
    transform[:3, :3] = quat2mat(quaternion)
    transform[:3, 3] = position
    return transform


def relative_pose(obj_position, obj_quaternion, tool_position, tool_quaternion):
    """Return the object's rigid pose in the tool coordinate frame."""
    obj_pos, obj_quat = _validate_pose(obj_position, obj_quaternion)
    tool_pos, tool_quat = _validate_pose(tool_position, tool_quaternion)
    obj_transform = _make_transform(obj_pos, obj_quat)
    tool_transform = _make_transform(tool_pos, tool_quat)
    return np.linalg.inv(tool_transform) @ obj_transform


def pose_change(reference, current):
    """Return translation in metres and rotation in radians for two poses."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    if reference.shape != (4, 4) or current.shape != (4, 4):
        raise ValueError("transforms must have shape (4, 4)")
    if not np.all(np.isfinite(reference)) or not np.all(np.isfinite(current)):
        raise ValueError("transforms must contain finite values")
    change = np.linalg.inv(reference) @ current
    translation_m = float(np.linalg.norm(change[:3, 3]))
    cos_theta = float(np.clip((np.trace(change[:3, :3]) - 1.0) / 2.0, -1.0, 1.0))
    return translation_m, float(np.arccos(cos_theta))
