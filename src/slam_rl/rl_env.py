"""Gymnasium adapter for a single, timestamped SLAM replay."""

from dataclasses import asdict, dataclass
import math
from numbers import Real
from typing import Mapping

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .replay_protocol import Backend, Snapshot, SnapshotError


@dataclass(frozen=True)
class EnvironmentConfig:
    scalars: int = 16
    max_tokens: int = 64
    token_width: int = 3
    critic: int = 4
    min_leaf_m: float = 0.01
    max_leaf_m: float = 1.0
    max_steps: int = 1024
    ape_weight: float = 0.1
    processing_weight: float = 0.001
    smoothness_weight: float = 0.01
    tracking_loss_penalty: float = 1.0

    def __post_init__(self):
        for key in ("scalars", "max_tokens", "token_width", "critic", "max_steps"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if not 0 < self.min_leaf_m < self.max_leaf_m < math.inf:
            raise ValueError("leaf bounds must be positive, finite and increasing")
        for key in ("ape_weight", "processing_weight", "smoothness_weight", "tracking_loss_penalty"):
            value = getattr(self, key)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")

    def metadata(self) -> Mapping:
        return asdict(self)


class SlamReplayEnv(gym.Env):
    """Convert valid replay snapshots into the current experiment's observation schema."""

    metadata = {"render_modes": []}

    def __init__(self, backend: Backend, config: EnvironmentConfig = EnvironmentConfig()):
        super().__init__()
        self.backend = backend
        self.config = config
        self.action_space = spaces.Box(0, 1, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Dict({
            "scalars": spaces.Box(-np.inf, np.inf, shape=(config.scalars,), dtype=np.float32),
            "tokens": spaces.Box(
                -np.inf, np.inf, shape=(config.max_tokens, config.token_width), dtype=np.float32,
            ),
            "token_mask": spaces.MultiBinary(config.max_tokens),
            "critic": spaces.Box(-np.inf, np.inf, shape=(config.critic,), dtype=np.float32),
        })
        self._episode = None
        self._last_episode_id = None
        self._finished = True

    def _observation(self, snapshot):
        def features(value, shape, name):
            try:
                array = np.asarray(value, dtype=np.float32)
            except (OverflowError, TypeError, ValueError) as error:
                raise SnapshotError(f"malformed {name} in replay snapshot") from error
            if array.shape != shape or not np.isfinite(array).all():
                raise SnapshotError(f"invalid shape or nonfinite {name} in replay snapshot")
            return array.copy()

        config = self.config
        try:
            size = len(snapshot.tokens)
        except TypeError as error:
            raise SnapshotError("snapshot is missing its token rows") from error
        if size > config.max_tokens:
            raise SnapshotError("snapshot contains more tokens than the schema permits")
        tokens = np.zeros((config.max_tokens, config.token_width), dtype=np.float32)
        mask = np.zeros(config.max_tokens, dtype=np.int8)
        if size:
            tokens[:size] = features(snapshot.tokens, (size, config.token_width), "tokens")
            mask[:size] = 1
        return {
            "scalars": features(snapshot.scalars, (config.scalars,), "scalars"),
            "tokens": tokens,
            "token_mask": mask,
            "critic": features(snapshot.critic, (config.critic,), "critic"),
        }

    @staticmethod
    def _validate(snapshot):
        if not isinstance(snapshot, Snapshot):
            raise SnapshotError("backend did not return a snapshot")
        if (not isinstance(snapshot.episode_id, str) or not snapshot.episode_id
                or type(snapshot.step) is not int or snapshot.step < 0):
            raise SnapshotError("snapshot has an invalid episode or step")
        if type(snapshot.stamp_ns) is not int or snapshot.stamp_ns < 0:
            raise SnapshotError("snapshot must carry a source timestamp in nanoseconds")
        if snapshot.status not in {"running", "completed", "tracking_lost"}:
            raise SnapshotError(f"unknown replay status {snapshot.status!r}")
        for key, value in (
            ("APE", snapshot.ape_m), ("processing time", snapshot.processing_s),
            ("applied leaf", snapshot.applied_leaf_m),
        ):
            if not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise SnapshotError(f"snapshot has invalid {key}")
        if snapshot.applied_leaf_m <= 0:
            raise SnapshotError("snapshot has no positive applied leaf")
        if snapshot.fresh_samples is not None and (
            type(snapshot.fresh_samples) is not int
            or snapshot.fresh_samples < 0
            or (snapshot.fresh_samples == 0 and snapshot.status != "tracking_lost")
        ):
            raise SnapshotError("snapshot has no fresh samples")

    @staticmethod
    def _info(snapshot):
        return {
            "episode_id": snapshot.episode_id,
            "step": snapshot.step,
            "stamp_ns": snapshot.stamp_ns,
            "leaf_m": float(snapshot.applied_leaf_m),
            "rolling_ape_m": float(snapshot.ape_m),
            "processing_s": float(snapshot.processing_s),
            "fresh_samples": snapshot.fresh_samples,
            "status": snapshot.status,
            "failure_reason": snapshot.failure_reason,
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._finished = True
        snapshot = self.backend.reset(seed=seed, options=options)
        self._validate(snapshot)
        if snapshot.step != 0 or snapshot.status != "running":
            raise SnapshotError("reset requires a ready step-zero snapshot")
        if snapshot.episode_id == self._last_episode_id:
            raise SnapshotError("reset returned the previous episode ID")
        observation = self._observation(snapshot)
        self._last_episode_id = snapshot.episode_id
        self._episode = snapshot
        self._finished = False
        return observation, self._info(snapshot)

    def step(self, action):
        if self._finished:
            raise RuntimeError("call reset before stepping")
        values = np.asarray(action, dtype=np.float32)
        if values.shape != (1,) or not self.action_space.contains(values):
            raise ValueError("action must be one finite float in [0, 1]")

        previous = self._episode
        config = self.config
        ratio = config.max_leaf_m / config.min_leaf_m
        fraction = float(values[0])
        requested_leaf = config.min_leaf_m * ratio ** fraction
        # A failed backend step may have advanced the episode. A retry requires reset.
        self._finished = True
        snapshot = self.backend.step(requested_leaf, episode_id=previous.episode_id, step=previous.step + 1)
        self._validate(snapshot)
        if snapshot.episode_id != previous.episode_id or snapshot.step != previous.step + 1:
            raise SnapshotError("snapshot does not match the requested episode and step")
        if snapshot.stamp_ns <= previous.stamp_ns:
            raise SnapshotError("snapshot contains a stale source timestamp")
        if not math.isclose(snapshot.applied_leaf_m, requested_leaf, rel_tol=2e-6, abs_tol=1e-8):
            raise SnapshotError("the requested leaf was not acknowledged")

        observation = self._observation(snapshot)
        terminated = snapshot.status in {"tracking_lost", "completed"}
        truncated = snapshot.step >= config.max_steps and not terminated
        previous_fraction = math.log(previous.applied_leaf_m / config.min_leaf_m) / math.log(ratio)
        components = {
            "rolling_ape": -config.ape_weight * snapshot.ape_m,
            "processing_time": -config.processing_weight * snapshot.processing_s,
            "action_change": -config.smoothness_weight * abs(fraction - previous_fraction),
            "tracking_loss": -config.tracking_loss_penalty if snapshot.status == "tracking_lost" else 0,
        }
        info = self._info(snapshot)
        info["requested_leaf_m"] = requested_leaf
        info["action"] = fraction
        info["reward_components"] = {key: float(value) for key, value in components.items()}
        info["reward"] = float(sum(components.values()))
        self._episode = snapshot
        self._finished = terminated or truncated
        return observation, info["reward"], terminated, truncated, info

    def close(self):
        self._finished = True
        self.backend.close()


def make_env(backend, **options):
    return SlamReplayEnv(backend, EnvironmentConfig(**options))
