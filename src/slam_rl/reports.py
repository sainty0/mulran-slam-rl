"""Group archived runs without silently changing their comparison conditions."""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean, median, stdev
from typing import Iterable


class ReportError(ValueError):
    """A runs comparison is incomplete or mixes incompatible experiments."""


_REQUIRED_CONDITIONS = (
    "sequence_id", "dataset_fingerprint", "replay_start_ns", "start_ns",
    "end_ns", "rate", "metric_definition", "max_gap_ns", "hardware",
)
_EXPERIMENT_FIELDS = (
    "warmup_leaf_m", "step_seconds", "max_odometry_lag_seconds", "minimum_coverage",
    "allow_missing_scans", "allow_invalid_segments",
)


def _finite_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _read_run(path: str | Path) -> dict:
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise ReportError(f"cannot read run record {path}: {exc}") from exc
    if not isinstance(record, dict) or record.get("schema_version") != 1:
        raise ReportError(f"{path}: expected version 1 run record")
    if not isinstance(record.get("run_id"), str) or not record["run_id"]:
        raise ReportError(f"{path}: expected run_id")
    return record


def _conditions(run: dict, parameter: str) -> dict:
    for key in _REQUIRED_CONDITIONS:
        if run.get(key) is None:
            raise ReportError(f"{run['run_id']}: missing comparison field {key}")
    parameters = run.get("parameters")
    if not isinstance(parameters, dict):
        raise ReportError(f"{run['run_id']}: missing parameters")
    parameters = parameters.get("lio_sam", parameters)
    if not isinstance(parameters, dict) or parameter not in parameters:
        raise ReportError(f"{run['run_id']}: parameters do not contain {parameter}")
    experiment = run.get("experiment", {})
    if not isinstance(experiment, dict):
        raise ReportError(f"{run['run_id']}: malformed experiment metadata")
    controls = {key: value for key, value in parameters.items() if key != parameter}
    source = run.get("image_source_sha256")
    return {
        **{key: run[key] for key in _REQUIRED_CONDITIONS},
        "parameters": controls,
        "experiment": {key: experiment.get(key) for key in _EXPERIMENT_FIELDS},
        "image_source_sha256": source,
        "image_id": run.get("image_id"),
        "environment_sha256": run.get("environment_sha256"),
    }


def _group(run: dict, parameter: str) -> tuple[tuple, dict]:
    if run.get("parameter") != parameter:
        raise ReportError(f"{run['run_id']}: expected varied parameter {parameter}")
    mode = run.get("mode")
    if mode == "fixed":
        leaf = run.get("fixed_leaf_m")
        parameters = run["parameters"].get("lio_sam", run["parameters"])
        if not _finite_number(leaf) or leaf <= 0 or leaf != parameters[parameter]:
            raise ReportError(f"{run['run_id']}: fixed leaf does not match {parameter}")
        return (0, float(leaf)), {"label": f"{parameter} = {leaf:g} m", "mode": mode, "leaf_m": float(leaf)}
    if mode == "policy":
        checkpoint = run.get("checkpoint")
        if not isinstance(checkpoint, str) or not checkpoint:
            raise ReportError(f"{run['run_id']}: policy run has no checkpoint")
        identity = run.get("checkpoint_sha256") or checkpoint
        legacy_bounds = run.get("legacy_bounds_m") or []
        normalizer = run.get("legacy_normalizer_sha256") or ""
        return (1, str(identity), normalizer, tuple(legacy_bounds)), {
            "label": f"PPO policy ({Path(checkpoint).name})",
            "mode": mode,
            "checkpoint": checkpoint,
            "checkpoint_sha256": run.get("checkpoint_sha256"),
            "legacy_normalizer_sha256": normalizer or None,
            "legacy_bounds_m": legacy_bounds or None,
        }
    raise ReportError(f"{run['run_id']}: expected fixed or policy mode, found {mode!r}")


def compare_runs(paths: Iterable[str | Path], *, parameter: str = "mappingSurfLeafSize") -> dict:
    """Return a JSON-ready comparison including failures and exact source run IDs."""
    reference = None
    grouped: dict[tuple, dict] = {}
    rows = []
    seen = set()
    for path in paths:
        run = _read_run(path)
        identifier = run["run_id"]
        if identifier in seen:
            raise ReportError(f"duplicate run ID {identifier}")
        seen.add(identifier)
        conditions = _conditions(run, parameter)
        if reference is None:
            reference = conditions
        else:
            mismatch = [key for key, value in conditions.items() if value != reference[key]]
            if mismatch:
                raise ReportError(f"{identifier}: incompatible comparison fields: {', '.join(mismatch)}")
        key, description = _group(run, parameter)
        group = grouped.setdefault(key, {
            **description,
            "ape_rmse_m": [],
            "run_ids": [],
            "successful_runs": 0,
            "failed_runs": 0,
        })
        status = run.get("status")
        if status not in ("ok", "failed", "interrupted"):
            raise ReportError(f"{identifier}: run is unfinished or has unknown status {status!r}")
        value = None
        if status == "ok":
            score = run.get("score")
            if (
                not isinstance(score, dict) or score.get("metric_definition") != run["metric_definition"]
                or not _finite_number(score.get("ape_rmse_m")) or score["ape_rmse_m"] < 0
            ):
                raise ReportError(f"{identifier}: successful run has no finite compatible APE score")
            value = float(score["ape_rmse_m"])
            group["ape_rmse_m"].append(value)
            group["successful_runs"] += 1
        else:
            group["failed_runs"] += 1
        group["run_ids"].append(identifier)
        rows.append({
            "run_id": identifier,
            "label": group["label"],
            "status": status,
            "ape_rmse_m": value,
            "failure": run.get("failure"),
            "failure_kind": run.get("failure_kind"),
            "source": str(Path(path).resolve()),
        })
    if reference is None:
        raise ReportError("provide at least one finished run record")
    groups = []
    for key in sorted(grouped):
        group = grouped[key]
        values = group["ape_rmse_m"]
        groups.append({
            **group,
            "mean_ape_rmse_m": mean(values) if values else None,
            "median_ape_rmse_m": median(values) if values else None,
            "stdev_ape_rmse_m": stdev(values) if len(values) > 1 else None,
        })
    return {"schema_version": 1, "parameter": parameter, "comparison": reference, "groups": groups, "runs": rows}
