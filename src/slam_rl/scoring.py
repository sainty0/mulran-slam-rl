"""TUM trajectory I/O and position APE with rigid SE(3) alignment."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import json
import math
from pathlib import Path
from typing import Sequence
from zipfile import BadZipFile, ZipFile


METRIC_DEFINITION = "translation_ape_rmse_se3_interpolated_gt_v1"
DEFAULT_MAX_GAP_NS = 50_000_000


class TrajectoryError(ValueError):
    """Trajectory input cannot produce a meaningful score."""


@dataclass(frozen=True)
class Pose:
    timestamp_ns: int
    position: tuple[float, float, float]
    quaternion_xyzw: tuple[float, float, float, float]


@dataclass(frozen=True)
class TrajectoryScore:
    ape_rmse_m: float
    matched_samples: int
    estimated_samples: int
    interval_coverage: float
    first_matched_ns: int
    last_matched_ns: int
    max_gap_ns: int
    metric_definition: str = METRIC_DEFINITION

    @property
    def sample_coverage(self) -> float:
        return self.matched_samples / self.estimated_samples


def seconds_to_ns(value: str) -> int:
    """Read a TUM timestamp without losing nanoseconds to float rounding."""
    try:
        ns = Decimal(value) * 1_000_000_000
    except InvalidOperation as exc:
        raise TrajectoryError(f"invalid seconds timestamp {value!r}") from exc
    if not ns.is_finite() or ns < 0 or ns != ns.to_integral_value():
        raise TrajectoryError(f"timestamp must resolve to nonnegative integer nanoseconds: {value!r}")
    return int(ns)


def read_tum(path: str | Path) -> tuple[Pose, ...]:
    """Read ordered finite TUM poses. Blank lines and comments are accepted."""
    path = Path(path)
    poses: list[Pose] = []
    try:
        with path.open(encoding="utf-8") as file:
            for number, line in enumerate(file, 1):
                fields = line.partition("#")[0].split()
                if not fields:
                    continue
                if len(fields) != 8:
                    raise TrajectoryError(f"{path}:{number}: expected a TUM timestamp and seven pose values")
                try:
                    stamp = seconds_to_ns(fields[0])
                    x, y, z, qx, qy, qz, qw = (float(field) for field in fields[1:])
                except ValueError as exc:
                    raise TrajectoryError(f"{path}:{number}: invalid TUM pose ({exc})") from exc
                if not all(map(math.isfinite, (x, y, z, qx, qy, qz, qw))):
                    raise TrajectoryError(f"{path}:{number}: pose contains a non-finite value")
                if not math.isclose(math.hypot(qx, qy, qz, qw), 1.0, abs_tol=0.005):
                    raise TrajectoryError(f"{path}:{number}: quaternion must have unit norm")
                if poses and stamp <= poses[-1].timestamp_ns:
                    raise TrajectoryError(f"{path}:{number}: timestamps must be strictly increasing")
                poses.append(Pose(stamp, (x, y, z), (qx, qy, qz, qw)))
    except (OSError, UnicodeError) as exc:
        raise TrajectoryError(f"cannot read TUM trajectory {path}: {exc}") from exc
    if not poses:
        raise TrajectoryError(f"{path}: no poses found")
    return tuple(poses)


def read_evo_stats(path: str | Path) -> dict[str, float]:
    """Read named statistics from an EVO archive, independent of member order."""
    try:
        with ZipFile(path) as archive:
            raw = json.loads(archive.read("stats.json"))
    except (OSError, BadZipFile, KeyError, ValueError) as exc:
        raise TrajectoryError(f"{path}: cannot load EVO stats.json ({exc})") from exc
    if not isinstance(raw, dict) or "rmse" not in raw:
        raise TrajectoryError(f"{path}: EVO stats.json has no RMSE")
    stats = {}
    for key, value in raw.items():
        if type(value) not in (float, int) or not math.isfinite(value):
            raise TrajectoryError(f"{path}: invalid EVO statistic {key!r}")
        stats[key] = float(value)
    if stats["rmse"] < 0:
        raise TrajectoryError(f"{path}: EVO RMSE cannot be negative")
    return stats


def score_trajectory(
    estimate_path: str | Path,
    ground_truth_path: str | Path,
    **kwargs,
) -> TrajectoryScore:
    return score_poses(read_tum(estimate_path), read_tum(ground_truth_path), **kwargs)


def score_poses(
    estimate: Sequence[Pose],
    ground_truth: Sequence[Pose],
    *,
    start_ns: int | None = None,
    end_ns: int | None = None,
    max_gap_ns: int = DEFAULT_MAX_GAP_NS,
    ground_truth_stamps: Sequence[int] | None = None,
    allow_degenerate: bool = False,
) -> TrajectoryScore:
    """Align positions without scale correction and with bounded GT interpolation.

    Coverage describes matched timestamps within the requested interval. Provide
    precomputed ground_truth_stamps to reuse a ground truth index online.
    """
    if not estimate or not ground_truth:
        raise TrajectoryError("no matched poses: estimate or ground truth is empty")
    if type(max_gap_ns) is not int or max_gap_ns <= 0:
        raise TrajectoryError("max_gap_ns must be a positive integer")
    start = estimate[0].timestamp_ns if start_ns is None else start_ns
    end = estimate[-1].timestamp_ns if end_ns is None else end_ns
    if start >= end:
        raise TrajectoryError("scored interval must have positive duration")
    if ground_truth_stamps is None:
        ground_truth_stamps = tuple(pose.timestamp_ns for pose in ground_truth)
    elif len(ground_truth_stamps) != len(ground_truth):
        raise TrajectoryError("ground truth timestamp index has the wrong number of poses")

    estimated = 0
    matched_times: list[int] = []
    est_positions = []
    gt_positions = []
    for pose in estimate:
        stamp = pose.timestamp_ns
        if not start <= stamp <= end:
            continue
        estimated += 1
        i = bisect_left(ground_truth_stamps, stamp)
        if i < len(ground_truth) and ground_truth_stamps[i] == stamp:
            position = ground_truth[i].position
        elif 0 < i < len(ground_truth):
            t0, t1 = ground_truth_stamps[i - 1], ground_truth_stamps[i]
            if t1 - t0 > max_gap_ns:
                continue
            alpha = (stamp - t0) / (t1 - t0)
            position = tuple(
                lower + alpha * (upper - lower)
                for lower, upper in zip(ground_truth[i - 1].position, ground_truth[i].position)
            )
        else:
            continue
        matched_times.append(stamp)
        est_positions.append(pose.position)
        gt_positions.append(position)

    if len(matched_times) < 3:
        raise TrajectoryError(f"need at least 3 matched poses, found {len(matched_times)} of {estimated}")
    try:
        import numpy as np
    except ImportError as exc:
        raise TrajectoryError("scoring requires NumPy in the active Python environment") from exc

    est = np.array(est_positions, dtype=float)
    gt = np.array(gt_positions, dtype=float)
    est -= est.mean(axis=0)
    gt -= gt.mean(axis=0)
    covariance = est.T @ gt
    if not np.all(np.isfinite(covariance)):
        raise TrajectoryError("non-finite covariance during trajectory alignment")
    try:
        u, singular_values, vh = np.linalg.svd(covariance)
    except np.linalg.LinAlgError as exc:
        raise TrajectoryError("trajectory alignment did not converge") from exc
    tolerance = singular_values[0] * max(covariance.shape) * np.finfo(covariance.dtype).eps
    if not allow_degenerate and singular_values[1] <= tolerance:
        raise TrajectoryError("degenerate matched trajectories: need non-collinear positions")
    reflection = np.eye(3)
    reflection[-1, -1] = np.sign(np.linalg.det(u @ vh))
    aligned_est = est @ (u @ reflection @ vh)
    rmse = float(np.sqrt(np.mean(np.sum((aligned_est - gt) ** 2, axis=1))))
    if not math.isfinite(rmse):
        raise TrajectoryError("non-finite APE after alignment")
    return TrajectoryScore(
        ape_rmse_m=rmse,
        matched_samples=len(matched_times),
        estimated_samples=estimated,
        interval_coverage=(matched_times[-1] - matched_times[0]) / (end - start),
        first_matched_ns=matched_times[0],
        last_matched_ns=matched_times[-1],
        max_gap_ns=max_gap_ns,
    )
