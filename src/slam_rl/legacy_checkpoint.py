"""Explicit inference adapter for trusted historical LiDAR policy artifacts.

The model layout and normalization deliberately match the original thesis
fork. See its GPL-3.0 license and rl_vo/policies/attention_policy.py.
"""

import math

import numpy as np
import torch
from torch import nn

from .learning import ActorCriticHeads, _evaluate_episode
from .rl_env import make_env


class LegacyPerceiver(nn.Module):
    def __init__(self):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(4, 64))
        self.kv_layers = nn.Sequential(nn.Linear(3, 64), nn.LayerNorm(64))
        self.multihead_attention = nn.MultiheadAttention(64, 4, batch_first=True)

    def forward(self, tokens):
        keys = self.kv_layers(tokens)
        queries = self.latents[None].expand(tokens.shape[0], -1, -1)
        encoded, _ = self.multihead_attention(
            queries, keys, keys, key_padding_mask=tokens.sum(-1) == 0,
        )
        return encoded.flatten(1)


class LegacyHeads(ActorCriticHeads):
    def __init__(self):
        super().__init__(16 + 256 + 4, 4)
        self.variable_encoder = LegacyPerceiver()


class LegacyPolicy(nn.Module):
    def __init__(self, mean, var):
        super().__init__()
        self.mlp_extractor = LegacyHeads()
        self.action_net = nn.Linear(256, 1)
        self.value_net = nn.Linear(256, 1)
        self.log_std = nn.Parameter(torch.zeros(1))
        self._mean = mean
        self._std = np.maximum(np.sqrt(var), 1e-6)
        self._previous_action = 0.0

    @torch.no_grad()
    def predict(self, obs):
        scalars = obs["scalars"].copy()
        scalars[-1] = self._previous_action  # Historic observations used the action fraction.
        raw = np.concatenate((scalars, obs["tokens"].reshape(-1), obs["critic"]))
        normalized = torch.from_numpy(((raw - self._mean) / self._std).astype(np.float32))
        tokens = normalized[16:208].reshape(1, 64, 3)
        encoded = self.mlp_extractor.variable_encoder(tokens) if tokens.sum() != 0 else normalized.new_zeros((1, 256))
        features = torch.cat((normalized[:16][None], encoded), dim=1)
        action = self.action_net(self.mlp_extractor.policy_net(features)).flatten()
        if not torch.isfinite(action).all():
            raise ValueError("legacy checkpoint produced a nonfinite action")
        action = action.clamp(0, 1).numpy()
        self._previous_action = float(action[0])
        return action


def load_legacy_policy(model_path, normalizer_path, *, min_leaf_m, max_leaf_m, confirm_trusted=False):
    """Load historical .pth and numerical statistics with explicit original bounds."""
    if not confirm_trusted:
        raise ValueError("historical .pth files use pickle and must come from a trusted run")
    if not 0 < min_leaf_m < max_leaf_m < math.inf:
        raise ValueError("pass the historical positive, increasing voxel bounds")
    with np.load(normalizer_path, allow_pickle=False) as arrays:
        if set(arrays.files) != {"mean", "var", "count"}:
            raise ValueError("legacy normalizer must contain mean, var and count")
        mean, var, count = (arrays[key] for key in ("mean", "var", "count"))
        if (
            mean.shape != (212,) or var.shape != (212,) or count.shape != ()
            or not np.isfinite(mean).all() or not np.isfinite(var).all() or np.any(var < 0)
            or not np.isfinite(count) or count <= 0
        ):
            raise ValueError("invalid historical LiDAR normalization statistics")
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    data = checkpoint.get("data", {})
    if (
        data.get("encoder_kwargs") != {
            "obs_dim_fixed": 16, "obs_dim_variable": 192, "variable_feature_dim": 3, "critique_dim": 4,
        }
        or data.get("net_arch") != {"pi": [256, 256], "vf": [256, 256]}
        or getattr(data.get("observation_space"), "shape", None) != (212,)
        or getattr(data.get("action_space"), "shape", None) != (1,)
        or data.get("use_sde") or data.get("squash_output")
    ):
        raise ValueError("unsupported historical LiDAR policy layout")
    policy = LegacyPolicy(mean, var)
    policy.load_state_dict(checkpoint["state_dict"], strict=True)
    if not all(torch.isfinite(value).all() for value in policy.state_dict().values()):
        raise ValueError("historical checkpoint has nonfinite parameters")
    return policy.eval()


def evaluate_legacy(backend, model_path, normalizer_path, *, min_leaf_m, max_leaf_m,
                    confirm_trusted=False, seed=0, options=None, episode_limit=None):
    """Run historical inference under the current replay and scoring protocol."""
    try:
        policy = load_legacy_policy(
            model_path, normalizer_path, min_leaf_m=min_leaf_m, max_leaf_m=max_leaf_m,
            confirm_trusted=confirm_trusted,
        )
        env = make_env(backend, min_leaf_m=min_leaf_m, max_leaf_m=max_leaf_m)
        return _evaluate_episode(env, policy.predict, seed, options, episode_limit)
    finally:
        backend.close()
