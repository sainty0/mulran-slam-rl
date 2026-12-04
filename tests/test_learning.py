from dataclasses import replace

import numpy as np
import pytest
import torch
from stable_baselines3.common.env_checker import check_env

from slam_rl.learning import evaluate, load_checkpoint, train
from slam_rl.replay_protocol import Snapshot, SnapshotError
from slam_rl.rl_env import make_env


class FakeReplay:
    """Deterministic test fixture implementing the production replay boundary."""

    def __init__(self, horizon=5, transform=None):
        self.horizon = horizon
        self.transform = transform
        self.episode = 0
        self.closed = False

    def _snapshot(self, leaf_m, step):
        return Snapshot(
            str(self.episode), step, step + 1, [float(step)] * 4,
            [[0.0, 0.0, 0.0], [step + 1, 2.0, -3.0]], [0.2] * 2,
            leaf_m, abs(leaf_m - 0.1) * 2, 0.04,
            "completed" if step == self.horizon else "running",
            fresh_samples=2,
        )

    def reset(self, seed=None, options=None):
        self.episode += 1
        return self._snapshot(0.4, 0)

    def step(self, leaf_m, *, episode_id, step):
        assert str(self.episode) == episode_id
        snapshot = self._snapshot(leaf_m, step)
        return self.transform(snapshot) if self.transform else snapshot

    def close(self):
        self.closed = True


OBS = {"scalars": 4, "max_tokens": 5, "critic": 2}


@pytest.fixture(autouse=True)
def small_torch_pool():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


def test_gym_contract_and_masks_and_termination():
    backend = FakeReplay(horizon=2)
    env = make_env(backend, **OBS)
    check_env(env)
    obs, _ = env.reset(seed=3)
    assert obs["token_mask"].tolist() == [1, 1, 0, 0, 0]
    assert not obs["tokens"].any(axis=1)[0]  # A zero-valued token is still real.
    action = np.array([0.5], dtype=np.float32)
    _, _, terminated, truncated, info = env.step(action)
    assert (terminated, truncated) == (False, False)
    assert info["leaf_m"] == pytest.approx(0.1)
    assert info["requested_leaf_m"] == info["leaf_m"]
    _, _, terminated, truncated, _ = env.step(action)
    assert (terminated, truncated) == (True, False)
    with pytest.raises(RuntimeError, match="reset"):
        env.step(action)
    env.close()
    assert backend.closed


def test_time_limit_and_tracking_failures_are_distinct():
    action = np.array([0.5], dtype=np.float32)
    time_limit = make_env(FakeReplay(), max_steps=1, **OBS)
    time_limit.reset()
    assert time_limit.step(action)[2:4] == (False, True)

    lost = make_env(
        FakeReplay(transform=lambda snapshot: replace(snapshot, status="tracking_lost", fresh_samples=0)),
        **OBS,
    )
    lost.reset()
    _, reward, terminated, truncated, info = lost.step(action)
    assert (terminated, truncated) == (True, False)
    assert reward <= -1
    assert info["reward_components"]["tracking_loss"] == -1


@pytest.mark.parametrize("fields, match", [
    ({"episode_id": "wrong"}, "episode and step"),
    ({"stamp_ns": 1}, "stale"),
    ({"fresh_samples": 0}, "fresh"),
    ({"applied_leaf_m": 0.9}, "acknowledged"),
    ({"ape_m": float("nan")}, "APE"),
])
def test_fault_ends_rollout(fields, match):
    backend = FakeReplay(transform=lambda snapshot: replace(snapshot, **fields))
    env = make_env(backend, **OBS)
    env.reset()
    with pytest.raises(SnapshotError, match=match):
        env.step(np.array([0.5], dtype=np.float32))
    with pytest.raises(RuntimeError, match="reset"):
        env.step(np.array([0.5], dtype=np.float32))


def test_finite_ppo_updates_round_trip_and_resume(tmp_path):
    run = tmp_path / "checkpoints"
    backend = FakeReplay()
    result = train(backend, run, total_timesteps=16, n_steps=8, batch_size=4, env_options=OBS)
    assert backend.closed
    assert result["timesteps"] == 16
    assert result["updates"] >= 2
    obs, _ = make_env(FakeReplay(), **OBS).reset()
    model1, norm1, manifest = load_checkpoint(run)
    assert sum(manifest["rollout_metrics"]["step_statuses"].values()) == 8
    assert 0 <= manifest["rollout_metrics"]["clipped_fraction"] <= 1
    model2, norm2, _ = load_checkpoint(result["checkpoint"])
    state = model1.policy.state_dict()
    assert all(torch.isfinite(item).all() for item in state.values())
    assert model1.policy.optimizer.state_dict()["state"]
    action1 = model1.predict(norm1.normalize_obs(obs), deterministic=True)[0]
    action2 = model2.predict(norm2.normalize_obs(obs), deterministic=True)[0]
    np.testing.assert_equal(action1, action2)
    altered = dict(obs, critic=obs["critic"] + 1000, tokens=obs["tokens"].copy())
    altered["tokens"][obs["token_mask"] == 0] = 1e8
    np.testing.assert_equal(model1.predict(norm1.normalize_obs(altered), deterministic=True)[0], action1)

    evaluated = evaluate(FakeReplay(), run)
    assert evaluated["steps"] == 5
    assert evaluated["terminated"] and not evaluated["truncated"]
    assert len(evaluated["steps_info"]) == 5
    resumed = train(FakeReplay(), tmp_path / "resumed", total_timesteps=8, resume=run)
    assert resumed["timesteps"] == 24


def test_fault_preserves_last_completed_update(tmp_path):
    replay = FakeReplay(horizon=100)

    def break_after_update(snapshot):
        if snapshot.step == 10:
            return replace(snapshot, fresh_samples=0)
        return snapshot

    replay.transform = break_after_update
    with pytest.raises(SnapshotError, match="fresh"):
        train(replay, tmp_path, total_timesteps=16, n_steps=8, batch_size=4, env_options=OBS)
    assert replay.closed
    _, _, manifest = load_checkpoint(tmp_path)
    assert manifest["timesteps"] == 8
