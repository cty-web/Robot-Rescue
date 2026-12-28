"""Local ACT adapter for RoboTwin adjust_bottle (not a vision-language model).

Inputs are the native RoboTwin head/left/right RGB observations and joint
state. Outputs are 14D joint/gripper commands. Caller owns simulator control,
episode limits and reset. Checkpoints are loaded on CPU with weights_only.
"""
from collections import deque
from contextlib import contextmanager
import io
import os
from pathlib import Path
import pickle
import sys

import cv2
import numpy as np
import torch
import yaml
from argparse import Namespace

ROOT = Path(__file__).resolve().parents[2]
ACT_DIR = ROOT / 'RoboTwin' / 'XPolicyLab' / 'policy' / 'ACT'
DEFAULT_CHECKPOINT_DIR = Path(__file__).resolve().parent / 'adjust_bottle' / 'demo_clean-100' / '100'
BLOCK_CHECKPOINT_DIR = Path(__file__).resolve().parent / 'handover_block' / 'demo_clean-50' / 'seed_1'
sys.path.insert(0, str(ROOT / 'RoboTwin'))
sys.path.insert(0, str(ACT_DIR / 'detr'))


class _RestrictedStatsUnpickler(pickle.Unpickler):
    """Allow only classes required by the pinned stats file, not arbitrary globals."""
    ALLOWED = {('numpy.core.multiarray', '_reconstruct'), ('numpy', 'ndarray'),
               ('numpy', 'dtype'), ('torch._utils', '_rebuild_tensor_v2'),
               ('collections', 'OrderedDict')}

    def find_class(self, module, name):
        if (module, name) == ('torch.storage', '_load_from_bytes'):
            return lambda data: torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f'Unsupported stats object: {module}.{name}')
        return super().find_class(module, name)


def _load_stats(path):
    with open(path, 'rb') as f:
        raw = _RestrictedStatsUnpickler(f).load()
    result = {}
    for key in ('qpos_mean', 'qpos_std', 'action_mean', 'action_std'):
        value = np.asarray(raw[key], dtype=np.float32)
        if value.shape != (14,) or not np.all(np.isfinite(value)):
            raise ValueError(f'Invalid normalization field: {key}')
        if key.endswith('_std') and np.any(value <= 0):
            raise ValueError(f'Nonpositive normalization field: {key}')
        result[key] = value
    return result


@contextmanager
def _build_context(backbone_module):
    """Do not download ImageNet weights: the checkpoint includes the backbone."""
    old_dim = os.environ.get('ACT_ACTION_DIM')
    old_main = backbone_module.is_main_process
    os.environ['ACT_ACTION_DIM'] = '14'
    backbone_module.is_main_process = lambda: False
    try:
        yield
    finally:
        backbone_module.is_main_process = old_main
        if old_dim is None:
            os.environ.pop('ACT_ACTION_DIM', None)
        else:
            os.environ['ACT_ACTION_DIM'] = old_dim


class ACTBottlePolicy:
    """Single-task policy; call reset per episode and get_action per observation."""

    CAMERA_NAMES = ('head_camera', 'left_camera', 'right_camera')
    CHECKPOINT_NAME = 'policy_epoch_6000_seed_100.ckpt'
    DEFAULT_CHECKPOINT_DIR = DEFAULT_CHECKPOINT_DIR

    def __init__(self, checkpoint_dir=None, device='cuda:0', temporal_agg=True):
        from XPolicyLab.policy.ACT.detr.models import build_ACT_model
        import XPolicyLab.policy.ACT.detr.models.backbone as backbone

        checkpoint_dir = Path(checkpoint_dir or self.DEFAULT_CHECKPOINT_DIR)
        self.device = torch.device(device)
        cfg = yaml.safe_load((ACT_DIR / 'deploy.yml').read_text())
        # The original 2025 RoboTwin adapter specifies head, left, right order.
        cfg.update(camera_names=list(self.CAMERA_NAMES), action_dim=14)
        with _build_context(backbone):
            self.model = build_ACT_model(Namespace(**cfg))
        weights = torch.load(checkpoint_dir / self.CHECKPOINT_NAME,
                             map_location='cpu', weights_only=True)
        if not weights or any(not key.startswith('model.') for key in weights):
            raise ValueError('Unexpected checkpoint format')
        self.model.load_state_dict({key[len('model.'):]: val for key, val in weights.items()}, strict=True)
        self.model.to(self.device).eval()
        self.stats = _load_stats(checkpoint_dir / 'dataset_stats.pkl')
        self.temporal_agg = bool(temporal_agg)
        self.reset()

    def reset(self):
        self.t = 0
        self.chunks = deque(maxlen=50)

    def predict_chunk(self, observation):
        joints = observation['joint_action']
        qpos = np.asarray(list(joints['left_arm']) + [joints['left_gripper']]
                          + list(joints['right_arm']) + [joints['right_gripper']], dtype=np.float32)
        if qpos.shape != (14,) or not np.all(np.isfinite(qpos)):
            raise ValueError('Expected finite 14D left/right arm and gripper state')
        images = []
        for camera in self.CAMERA_NAMES:
            rgb = np.asarray(observation['observation'][camera]['rgb'])
            if rgb.ndim != 3 or rgb.shape[2] != 3:
                raise ValueError(f'Expected RGB image for {camera}')
            image = cv2.resize(rgb, (640, 480), interpolation=cv2.INTER_LINEAR)
            images.append(np.moveaxis(image.astype(np.float32) / 255.0, -1, 0))
        q = torch.from_numpy((qpos - self.stats['qpos_mean']) / self.stats['qpos_std']).to(self.device)[None]
        x = torch.from_numpy(np.stack(images)).to(self.device)[None]
        mean = torch.tensor([.485, .456, .406], device=self.device)[None, None, :, None, None]
        std = torch.tensor([.229, .224, .225], device=self.device)[None, None, :, None, None]
        with torch.inference_mode():
            normalized = self.model(q, (x - mean) / std, None)[0][0].cpu().numpy()
        actions = normalized * self.stats['action_std'] + self.stats['action_mean']
        if actions.shape != (50, 14) or not np.all(np.isfinite(actions)):
            raise ValueError('Policy produced invalid action chunk')
        return actions

    def get_action(self, observation):
        if not self.temporal_agg:
            if self.t % 50 == 0:
                self.current_chunk = self.predict_chunk(observation)
            result = self.current_chunk[self.t % 50]
        else:
            self.chunks.append((self.t, self.predict_chunk(observation)))
            active = [(start, chunk) for start, chunk in self.chunks if self.t - start < len(chunk)]
            values = np.stack([chunk[self.t - start] for start, chunk in active])
            weights = np.exp(-0.01 * np.arange(len(values)))
            result = np.average(values, axis=0, weights=weights)
        self.t += 1
        return np.asarray(result, dtype=np.float32)


class ACTHandoverPolicy(ACTBottlePolicy):
    """Separately trained handover model; camera order follows its model card."""

    CAMERA_NAMES = ('head_camera', 'right_camera', 'left_camera')
    CHECKPOINT_NAME = 'policy_last.ckpt'
    DEFAULT_CHECKPOINT_DIR = BLOCK_CHECKPOINT_DIR
