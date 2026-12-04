import numpy as np
import pytest
import torch
from gymnasium import spaces

from slam_rl.legacy_checkpoint import LegacyPolicy, load_legacy_policy


def test_legacy_policy_requires_original_bounds_and_restores_two_file_format(tmp_path):
    weights = tmp_path / "historical.pth"
    normalizer = tmp_path / "historical_rms.npz"
    mean, var = np.zeros(212, dtype=np.float32), np.ones(212, dtype=np.float32)
    np.savez(normalizer, mean=mean, var=var, count=10)
    source = LegacyPolicy(mean, var).eval()
    torch.save({
        "state_dict": source.state_dict(),
        "data": {
            "encoder_kwargs": {
                "obs_dim_fixed": 16, "obs_dim_variable": 192, "variable_feature_dim": 3, "critique_dim": 4,
            },
            "net_arch": {"pi": [256, 256], "vf": [256, 256]},
            "observation_space": spaces.Box(-np.inf, np.inf, shape=(212,), dtype=np.float32),
            "action_space": spaces.Box(0, 1, shape=(1,), dtype=np.float32),
        },
    }, weights)
    with pytest.raises(ValueError, match="trusted run"):
        load_legacy_policy(weights, normalizer, min_leaf_m=0.0005, max_leaf_m=1.0)
    with pytest.raises(ValueError, match="voxel bounds"):
        load_legacy_policy(weights, normalizer, min_leaf_m=0.0, max_leaf_m=1.0, confirm_trusted=True)

    loaded = load_legacy_policy(weights, normalizer, min_leaf_m=0.0005, max_leaf_m=1.0, confirm_trusted=True)
    obs = {
        "scalars": np.ones(16, dtype=np.float32),
        "tokens": np.zeros((64, 3), dtype=np.float32),
        "critic": np.ones(4, dtype=np.float32),
    }
    np.testing.assert_array_equal(loaded.predict(obs), source.predict(obs))
    obs["tokens"][0] = [1, 2, 3]
    np.testing.assert_array_equal(loaded.predict(obs), source.predict(obs))
