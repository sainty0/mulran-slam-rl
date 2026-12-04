"""Train and evaluate the replay policy with upstream SB3 PPO."""

from collections import Counter, defaultdict
import hashlib
import json
from importlib.metadata import version
import os
from pathlib import Path
import random
import shutil
import tempfile
from uuid import uuid4

import numpy as np
import torch
from torch import nn

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from .rl_env import EnvironmentConfig, make_env


BUNDLE_VERSION = 1
NORMALIZED_KEYS = ("scalars", "critic")


class PerceiverFeatures(BaseFeaturesExtractor):
    """Summarize available token rows with the query attention used in the thesis."""

    def __init__(self, observation_space):
        scalars = observation_space["scalars"].shape[0]
        self.critic_dim = observation_space["critic"].shape[0]
        width = observation_space["tokens"].shape[1]
        num_queries, latent_dim = 4, 64
        super().__init__(observation_space, scalars + num_queries * latent_dim + self.critic_dim)
        self.queries = nn.Parameter(torch.randn(num_queries, latent_dim))
        self.tokens = nn.Sequential(nn.Linear(width, latent_dim), nn.LayerNorm(latent_dim))
        self.attention = nn.MultiheadAttention(latent_dim, 4, batch_first=True)

    def forward(self, obs):
        tokens = obs["tokens"]
        present = obs["token_mask"].bool()
        has_tokens = present.any(dim=1)
        # Attention over an entirely masked row produces NaNs. Expose one
        # dummy slot for those rows, then discard their attention result.
        valid = present.clone()
        valid[:, 0] |= ~has_tokens
        tokens = torch.where(present.unsqueeze(-1), tokens, torch.zeros_like(tokens))
        tokens = self.tokens(torch.sign(tokens) * torch.log1p(torch.abs(tokens)))
        queries = self.queries.unsqueeze(0).expand(tokens.shape[0], -1, -1)
        encoded, _ = self.attention(queries, tokens, tokens, key_padding_mask=~valid, need_weights=False)
        encoded = torch.where(has_tokens[:, None, None], encoded, torch.zeros_like(encoded))
        return torch.cat((obs["scalars"], encoded.flatten(1), obs["critic"]), dim=1)


class ActorCriticHeads(nn.Module):
    def __init__(self, features_dim, critic_dim, hidden=(256, 256)):
        super().__init__()
        self.actor_size = features_dim - critic_dim
        self.policy_net = self._mlp(self.actor_size, hidden)
        self.value_net = self._mlp(features_dim, hidden)
        self.latent_dim_pi = self.latent_dim_vf = hidden[-1]

    @staticmethod
    def _mlp(input_dim, hidden):
        layers = []
        for output_dim in hidden:
            layers.extend((nn.Linear(input_dim, output_dim), nn.ReLU()))
            input_dim = output_dim
        return nn.Sequential(*layers)

    def forward_actor(self, features):
        return self.policy_net(features[..., :self.actor_size])

    def forward_critic(self, features):
        return self.value_net(features)

    def forward(self, features):
        return self.forward_actor(features), self.forward_critic(features)


class SlamPolicy(MultiInputActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("features_extractor_class", PerceiverFeatures)
        kwargs["ortho_init"] = False
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self):
        self.mlp_extractor = ActorCriticHeads(self.features_dim, self.observation_space["critic"].shape[0])


class ReplayPPO(PPO):
    _checkpoint = None

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["_checkpoint"]

    def train(self):
        super().train()
        if self._checkpoint is not None:
            self._checkpoint(self)


class ActionStatistics(BaseCallback):
    def _on_rollout_start(self):
        self._clipped = self._actions = 0
        self._samples = defaultdict(list)
        self._statuses = Counter()

    def _on_step(self):
        raw = self.locals["actions"]
        clipped = self.locals["clipped_actions"]
        self._clipped += int(np.count_nonzero(raw != clipped))
        self._actions += raw.size
        for info, sampled, executed in zip(self.locals["infos"], raw, clipped):
            self._samples["raw_action"].append(float(sampled[0]))
            self._samples["clipped_action"].append(float(executed[0]))
            self._samples["leaf_m"].append(info["leaf_m"])
            if info["fresh_samples"] is not None:
                self._samples["fresh_samples"].append(info["fresh_samples"])
            for key, value in info["reward_components"].items():
                self._samples[f"reward_{key}"].append(value)
            self._statuses[info["status"]] += 1
        return True

    def _on_rollout_end(self):
        self.summary = {f"{key}_mean": float(np.mean(values)) for key, values in self._samples.items()}
        self.summary["clipped_fraction"] = self._clipped / self._actions
        self.summary["step_statuses"] = dict(self._statuses)


def _normalizer(backend, options, *, training):
    vector = DummyVecEnv([lambda: make_env(backend, **options)])
    return VecNormalize(vector, training=training, norm_obs=True, norm_reward=False,
                        norm_obs_keys=list(NORMALIZED_KEYS), clip_obs=10.0)


def _save_normalizer(wrapper, path):
    values = {}
    for key in NORMALIZED_KEYS:
        rms = wrapper.obs_rms[key]
        values[f"{key}_mean"] = rms.mean
        values[f"{key}_var"] = rms.var
        values[f"{key}_count"] = rms.count
    np.savez(path, **values)


def _restore_normalizer(wrapper, path):
    with np.load(path, allow_pickle=False) as values:
        for key in NORMALIZED_KEYS:
            rms = wrapper.obs_rms[key]
            mean, var, count = (values[f"{key}_{name}"] for name in ("mean", "var", "count"))
            if (
                mean.shape != rms.mean.shape or var.shape != rms.var.shape or count.shape != ()
                or not np.isfinite(mean).all() or not np.isfinite(var).all() or np.any(var < 0)
                or not np.isfinite(count) or count <= 0
            ):
                raise ValueError(f"invalid checkpoint normalization statistics for {key}")
            rms.mean, rms.var, rms.count = mean.copy(), var.copy(), float(count)


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _save_rng(path):
    algorithm, keys, pos, has_gauss, cached_gauss = np.random.get_state()
    np.savez(
        path, algorithm=algorithm, keys=keys, pos=pos, has_gauss=has_gauss, cached_gauss=cached_gauss,
        python=json.dumps(random.getstate()), torch_cpu=torch.get_rng_state().numpy(),
    )


def _restore_rng(path):
    with np.load(path, allow_pickle=False) as state:
        random_version, random_values, random_gauss = json.loads(str(state["python"]))
        random.setstate((random_version, tuple(random_values), random_gauss))
        np.random.set_state((
            str(state["algorithm"]), state["keys"], int(state["pos"]),
            int(state["has_gauss"]), float(state["cached_gauss"]),
        ))
        torch.set_rng_state(torch.from_numpy(state["torch_cpu"]))


def _save_bundle(root, model, normalizer, config, rollout):
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"step-{model.num_timesteps:09d}-{uuid4().hex[:8]}"
    temp = Path(tempfile.mkdtemp(prefix=".bundle-", dir=str(root)))
    pointer = root / f".latest-{uuid4().hex}.json"
    try:
        model.save(temp / "model.zip")
        _save_normalizer(normalizer, temp / "normalizer.npz")
        _save_rng(temp / "rng.npz")
        metadata = {
            "schema_version": BUNDLE_VERSION,
            "environment": config,
            "timesteps": model.num_timesteps,
            "updates": model._n_updates,
            "rollout_metrics": rollout,
            "n_steps": model.n_steps,
            "batch_size": model.batch_size,
            "dependencies": {name: version(name) for name in ("stable-baselines3", "gymnasium", "torch", "numpy")},
            "files": {name: _sha256(temp / name) for name in ("model.zip", "normalizer.npz", "rng.npz")},
        }
        _write_json(temp / "manifest.json", metadata)
        temp.rename(path)
        _write_json(pointer, {"bundle": path.name})
        os.replace(pointer, root / "latest.json")
    finally:
        if pointer.exists():
            pointer.unlink()
        if temp.exists():
            shutil.rmtree(temp)
    return path


def checkpoint_metadata(path):
    """Resolve a checkpoint directory and verify its schema and file hashes."""
    path = Path(path).resolve()
    pointer = path / "latest.json"
    if pointer.is_file():
        name = json.loads(pointer.read_text(encoding="utf-8"))["bundle"]
        if not isinstance(name, str) or not name.startswith("step-") or Path(name).name != name:
            raise ValueError("invalid checkpoint pointer")
        path = path / name
    manifest_file = path / "manifest.json"
    if not manifest_file.is_file():
        raise ValueError(f"checkpoint manifest is missing: {manifest_file}")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != BUNDLE_VERSION:
        raise ValueError(f"unsupported checkpoint schema in {manifest_file}")
    EnvironmentConfig(**manifest["environment"])
    for name in ("model.zip", "normalizer.npz", "rng.npz"):
        artifact = path / name
        if not artifact.is_file() or manifest.get("files", {}).get(name) != _sha256(artifact):
            raise ValueError(f"checkpoint artifact failed integrity check: {artifact}")
    for name in ("stable-baselines3", "gymnasium"):
        expected = manifest["dependencies"].get(name)
        if expected != version(name):
            raise ValueError(f"checkpoint requires {name} {expected}, installed {version(name)}")
    return path, manifest


class _InferenceOnly:
    def reset(self, seed=None, options=None):
        raise RuntimeError("checkpoint was opened without a replay backend")

    def step(self, leaf_m, *, episode_id, step):
        raise RuntimeError("checkpoint was opened without a replay backend")

    def close(self):
        pass


def _load_model(path, wrapper):
    _restore_normalizer(wrapper, path / "normalizer.npz")
    return ReplayPPO.load(path / "model.zip", env=wrapper, device="cpu")


def load_checkpoint(checkpoint_dir, backend=None):
    """Load a locally produced checkpoint; SB3 model files are trusted artifacts."""
    path, manifest = checkpoint_metadata(checkpoint_dir)
    wrapper = _normalizer(backend if backend is not None else _InferenceOnly(),
                          manifest["environment"], training=False)
    try:
        model = _load_model(path, wrapper)
    except BaseException:
        wrapper.close()
        raise
    return model, wrapper, manifest


def train(backend, checkpoint_dir, *, total_timesteps, seed=0, n_steps=None, batch_size=None,
          env_options=None, resume=None):
    """Run complete PPO rollouts and keep the last successful update on error."""
    checkpoint_dir = Path(checkpoint_dir)
    wrapper = None
    saved = None
    try:
        if type(total_timesteps) is not int or total_timesteps < 1:
            raise ValueError("total_timesteps must be a positive integer")
        if resume is not None:
            resume_path, manifest = checkpoint_metadata(resume)
            config = manifest["environment"]
            if env_options is not None and EnvironmentConfig(**env_options).metadata() != config:
                raise ValueError("resume requires the saved environment configuration")
            if n_steps is not None and n_steps != manifest["n_steps"]:
                raise ValueError("resume requires the saved rollout length")
            if batch_size is not None and batch_size != manifest["batch_size"]:
                raise ValueError("resume requires the saved batch size")
            wrapper = _normalizer(backend, config, training=True)
            model = _load_model(resume_path, wrapper)
            _restore_rng(resume_path / "rng.npz")
        else:
            config = EnvironmentConfig(**(env_options or {})).metadata()
            n_steps = n_steps if n_steps is not None else 128
            batch_size = batch_size if batch_size is not None else min(64, n_steps)
            if n_steps < 2 or batch_size < 2 or n_steps % batch_size:
                raise ValueError("batch_size must divide n_steps and both must be at least two")
            wrapper = _normalizer(backend, config, training=True)
            model = ReplayPPO(SlamPolicy, wrapper, n_steps=n_steps, batch_size=batch_size,
                              seed=seed, device="cpu", n_epochs=4)

        statistics = ActionStatistics()

        def checkpoint(current_model):
            nonlocal saved
            if not all(torch.isfinite(value).all() for value in current_model.policy.state_dict().values()):
                raise RuntimeError("PPO update produced nonfinite policy parameters")
            saved = _save_bundle(checkpoint_dir, current_model, wrapper, config, statistics.summary)

        model._checkpoint = checkpoint
        model.learn(total_timesteps=total_timesteps, reset_num_timesteps=resume is None,
                    callback=statistics)
        return {"checkpoint": str(saved), "timesteps": model.num_timesteps, "updates": model._n_updates}
    finally:
        if wrapper is None:
            backend.close()
        else:
            wrapper.close()


def _evaluate_episode(env, action, seed, options, episode_limit):
    if episode_limit is not None and (type(episode_limit) is not int or episode_limit < 1):
        raise ValueError("episode_limit must be a positive integer")
    obs, reset_info = env.reset(seed=seed, options=options)
    terminated = truncated = False
    steps_info = []
    total_reward = 0.0
    while not (terminated or truncated):
        obs, reward, terminated, truncated, info = env.step(action(obs))
        total_reward += reward
        steps_info.append(info)
        if episode_limit is not None and len(steps_info) >= episode_limit and not terminated:
            truncated = True
    return {
        "episode_id": reset_info["episode_id"],
        "steps": len(steps_info),
        "reward": total_reward,
        "terminated": terminated,
        "truncated": truncated,
        "status": steps_info[-1]["status"],
        "steps_info": steps_info,
    }


def evaluate(backend, checkpoint_dir, *, seed=0, options=None, episode_limit=None):
    """Evaluate deterministically with frozen statistics and no auto-reset."""
    normalizer = None
    try:
        path, manifest = checkpoint_metadata(checkpoint_dir)
        normalizer = _normalizer(backend, manifest["environment"], training=False)
        model = _load_model(path, normalizer)
        env = normalizer.venv.envs[0]
        return _evaluate_episode(
            env, lambda obs: model.predict(normalizer.normalize_obs(obs), deterministic=True)[0],
            seed, options, episode_limit,
        )
    finally:
        if normalizer is None:
            backend.close()
        else:
            normalizer.close()
