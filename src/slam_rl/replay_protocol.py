"""Data exchanged between the replay runtime and the learning environment."""

from dataclasses import dataclass
from typing import Literal, Optional, Protocol, Sequence


@dataclass(frozen=True)
class Snapshot:
    episode_id: str
    step: int
    stamp_ns: int
    scalars: Sequence[float]
    tokens: Sequence[Sequence[float]]
    critic: Sequence[float]
    applied_leaf_m: float
    ape_m: float = 0.0
    processing_s: float = 0.0
    status: Literal["running", "completed", "tracking_lost"] = "running"
    fresh_samples: Optional[int] = None
    failure_reason: Optional[str] = None


class SnapshotError(RuntimeError):
    """Replay data is unusable and the current rollout should be discarded."""


class Backend(Protocol):
    def reset(self, seed=None, options=None) -> Snapshot: ...

    def step(self, leaf_m: float, *, episode_id: str, step: int) -> Snapshot: ...

    def close(self) -> None: ...
