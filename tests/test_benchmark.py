import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from slam_rl import cli
from slam_rl.benchmark import run_benchmark
from slam_rl.scoring import METRIC_DEFINITION


def _yaml(path, value):
    path.write_text(yaml.safe_dump(value), encoding="utf-8")
    return path


def _spec(tmp_path, *, research=False):
    windows = {
        "train": ("KAIST01", "train.yaml"),
        "validation": ("KAIST02", "validation.yaml"),
        "test": ("Riverside01", "test.yaml"),
    }
    for sequence, name in windows.values():
        _yaml(tmp_path / name, dict(sequence=sequence, warmup_seconds=4, duration_seconds=12, step_seconds=1))
    spec = {
        "schema_version": 1,
        "purpose": "research" if research else "pilot",
        "training": "train.yaml",
        "test": ["test.yaml"],
        "seeds": [0, 1],
        "training_timesteps": 128 if research else 32,
    }
    if research:
        spec.update(validation=["validation.yaml"], fixed_leaf_candidates_m=[0.2, 0.4],
                    validation_repeats=2, test_repeats=2)
    else:
        spec["pilot_fixed_leaf_m"] = 0.4
    return _yaml(tmp_path / "study.yaml", spec)


@pytest.fixture
def paths(tmp_path):
    return {
        "dataset": tmp_path / "mulran",
        "runs": tmp_path / "runs",
        "parameters": _yaml(tmp_path / "params.yaml", {"lio_sam": {"mappingSurfLeafSize": 0.4}}),
    }


def _mock_run(monkeypatch, *, training_failure=None, incompatible=False, alias=False, validation_failure=False):
    calls = []

    def prepare(paths, path):
        sequence = cli.yaml_mapping(path)["sequence"]
        identity = sequence if not alias else "same-drive"
        manifest = SimpleNamespace(
            sequence_id=sequence, raw_root=paths["dataset"] / identity, fingerprint=identity,
        )
        return {}, manifest, None, 0.8

    def execute(paths, path, mode, *, seed, setup, **kwargs):
        sequence = setup[1].sequence_id
        calls.append((sequence, mode, seed, kwargs))
        run = paths["runs"] / "native-run"
        run.mkdir(parents=True)
        leaf = kwargs.get("leaf", 0.4)
        record = {
            "schema_version": 1,
            "run_id": paths["runs"].name,
            "status": "ok",
            "mode": mode,
            "parameter": "mappingSurfLeafSize",
            "parameters": {"mappingSurfLeafSize": leaf, "mappingCornerLeafSize": 0.2},
            "fixed_leaf_m": leaf,
            "sequence_id": sequence,
            "dataset_fingerprint": setup[1].fingerprint,
            "replay_start_ns": 1,
            "start_ns": 2,
            "end_ns": 5,
            "rate": 1.0,
            "metric_definition": METRIC_DEFINITION,
            "max_gap_ns": 50_000_000,
            "hardware": {"image_platform": "incompatible" if incompatible and mode == "policy" else "native"},
        }
        failed = ((mode == "train" and seed == training_failure)
                  or (validation_failure and sequence == "KAIST02" and leaf == 0.2))
        if failed:
            record.update(status="failed", failure="synthetic failure", failure_kind="replay_error")
        elif mode == "train":
            checkpoint = run / "checkpoint"
            checkpoint.mkdir()
            record["training"] = {"checkpoint": str(checkpoint), "timesteps": kwargs["timesteps"]}
        else:
            location = run / "episode"
            location.mkdir()
            with (location / "steps.jsonl").open("w", encoding="utf-8") as file:
                for step, count, time in [(0, 1, 100.0), (1, 2, 0.010), (2, 1, 0.020)]:
                    file.write(json.dumps({"step": step, "processing_samples": count, "processing_s": time}) + "\n")
            record["estimate"] = "episode/estimate.tum"
            record["score"] = {
                "ape_rmse_m": (0.5 if seed == 0 else 1.25) if mode == "policy" else (leaf if sequence == "KAIST02" else 1.0),
                "sample_coverage": 0.95,
                "interval_coverage": 0.85,
                "metric_definition": METRIC_DEFINITION,
            }
            if mode == "policy":
                record["checkpoint"] = str(kwargs["checkpoint"])
                record["checkpoint_sha256"] = f"trained-seed-{seed}"
        cli.write_json(run / "run.json", record)
        if failed:
            raise RuntimeError("synthetic failure")
        return {"status": "ok", "run": str(run)}

    monkeypatch.setattr(cli, "experiment_setup", prepare)
    monkeypatch.setattr(cli, "execute", execute)
    return calls


def test_plan_enforces_disjoint_sequences_and_uses_no_runtime(tmp_path, paths):
    spec = _spec(tmp_path)
    plan = run_benchmark(paths, spec, plan_only=True)
    assert plan["status"] == "planned"
    assert not paths["runs"].exists()
    assert plan["roles"]["training"][0]["sequence"] == "KAIST01"
    experiment = cli.yaml_mapping(tmp_path / "test.yaml")
    _yaml(tmp_path / "test.yaml", {**experiment, "sequence": "KAIST01"})
    with pytest.raises(ValueError, match="distinct sequences"):
        run_benchmark(paths, spec, plan_only=True)


def test_preflight_rejects_dataset_aliases(tmp_path, paths, monkeypatch):
    calls = _mock_run(monkeypatch, alias=True)
    with pytest.raises(ValueError, match="alias the same dataset"):
        run_benchmark(paths, _spec(tmp_path))
    assert not calls


def test_pilot_pairs_two_independent_checkpoints_and_records_scored_measurements(tmp_path, paths, monkeypatch):
    calls = _mock_run(monkeypatch)
    report = run_benchmark(paths, _spec(tmp_path))
    assert report["status"] == "ok"
    assert report["baseline_selection"] == "predefined_pilot"
    assert [(seq, mode, seed) for seq, mode, seed, _ in calls] == [
        ("KAIST01", "train", 0), ("KAIST01", "train", 1),
        ("Riverside01", "fixed", 0), ("Riverside01", "policy", 0),
        ("Riverside01", "policy", 1), ("Riverside01", "fixed", 1),
    ]
    route = report["summary"]["Riverside01"]
    assert route["pairs_matched"] == 2
    assert route["mean_delta_across_seeds"]["ape_rmse_m"] == pytest.approx(-0.125)
    pair = report["test"]["Riverside01"][0]
    assert pair["fixed"]["metrics"]["mapping_processing_mean_ms"] == pytest.approx(40 / 3)
    assert pair["fixed"]["metrics"]["sample_coverage"] == 0.95
    assert pair["policy"]["checkpoint_sha256"] == "trained-seed-0"
    root = Path(report["run"])
    assert json.loads((root / "benchmark.json").read_text()) == report
    portable = run_benchmark(paths, root / "protocol" / "benchmark.yaml", plan_only=True)
    assert portable["roles"] == run_benchmark(paths, tmp_path / "study.yaml", plan_only=True)["roles"]


def test_research_selects_baseline_from_validation_before_held_out_runs(tmp_path, paths, monkeypatch):
    calls = _mock_run(monkeypatch, validation_failure=True)
    report = run_benchmark(paths, _spec(tmp_path, research=True))
    validation = [call for call in calls if call[0] == "KAIST02"]
    assert len(validation) == 4
    assert all(call[1] == "fixed" for call in validation)
    assert not any(call[0] == "Riverside01" for call in calls[:4])
    assert report["fixed_leaf_m"] == 0.4
    assert report["status"] == "incomplete"
    assert report["validation"]["0.2"][0]["failure_kind"] == "replay_error"
    assert report["summary"]["Riverside01"]["pairs_matched"] == 4


def test_failed_training_is_counted_and_missing_policy_score_does_not_become_zero(tmp_path, paths, monkeypatch):
    _mock_run(monkeypatch, training_failure=1)
    report = run_benchmark(paths, _spec(tmp_path))
    route = report["summary"]["Riverside01"]
    assert report["status"] == "incomplete"
    assert report["training"]["1"]["status"] == "failed"
    assert route["pairs_matched"] == 1
    assert route["runs"]["policy"]["skipped"] == 1
    assert route["runs"]["fixed"]["ok"] == 2
    assert route["by_seed"]["1"]["mean_delta"] is None
    assert route["stdev_delta_across_seeds"] is None


def test_incompatible_conditions_exclude_the_pair(tmp_path, paths, monkeypatch):
    _mock_run(monkeypatch, incompatible=True)
    report = run_benchmark(paths, _spec(tmp_path))
    route = report["summary"]["Riverside01"]
    assert report["status"] == "incomplete"
    assert route["pairs_matched"] == 0
    assert route["pairs_incompatible"] == 2
    assert route["mean_delta_across_seeds"] is None
