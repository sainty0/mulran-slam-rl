"""Run a sequence-disjoint experiment with a frozen fixed-leaf baseline."""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean, stdev
import subprocess
import time
from typing import NamedTuple

from .reports import ReportError, compare_runs


class Window(NamedTuple):
    sequence: str
    source: Path
    digest: str


def _nonempty_list(value, name):
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a nonempty list")
    return value


def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _leaf(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError("fixed leaf sizes must be finite positive numbers in meters")
    return float(value)


def _load_spec(path):
    from . import cli

    config = cli.yaml_mapping(path)
    known = {
        "schema_version", "purpose", "seeds", "training_timesteps", "training",
        "validation", "test", "fixed_leaf_candidates_m", "pilot_fixed_leaf_m",
        "validation_repeats", "test_repeats",
    }
    unknown = set(config) - known
    if unknown:
        raise ValueError("unknown benchmark fields: " + ", ".join(map(str, unknown)))
    purpose = config.get("purpose")
    if type(config.get("schema_version")) is not int or config["schema_version"] != 1:
        raise ValueError("benchmark requires schema_version 1")
    if purpose not in ("pilot", "research"):
        raise ValueError("benchmark purpose must be pilot or research")
    seeds = _nonempty_list(config.get("seeds"), "seeds")
    if (any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
            or len(seeds) < 2 or len(set(seeds)) != len(seeds)):
        raise ValueError("seeds must contain at least two distinct unsigned 32-bit integers")
    steps = _positive_int(config.get("training_timesteps"), "training_timesteps")
    validation_repeats = _positive_int(config.get("validation_repeats", 1), "validation_repeats")
    test_repeats = _positive_int(config.get("test_repeats", 1), "test_repeats")
    validation = config.get("validation", [])
    candidates = config.get("fixed_leaf_candidates_m", [])
    if purpose == "pilot":
        if steps != 32 or validation != [] or candidates != []:
            raise ValueError("pilot benchmarks require 32 training steps and a predefined baseline without validation")
        baseline = _leaf(config.get("pilot_fixed_leaf_m"))
    else:
        if "pilot_fixed_leaf_m" in config or steps % 128:
            raise ValueError("research benchmarks select a baseline on validation and use whole 128-step PPO rollouts")
        _nonempty_list(validation, "validation")
        candidates = [_leaf(leaf) for leaf in _nonempty_list(candidates, "fixed_leaf_candidates_m")]
        if len(set(candidates)) != len(candidates):
            raise ValueError("fixed_leaf_candidates_m has duplicate leaf sizes")
        baseline = None

    roles = {
        "training": [config.get("training")],
        "validation": validation,
        "test": _nonempty_list(config.get("test"), "test"),
    }
    seen = {}
    windows = {}
    for role, names in roles.items():
        windows[role] = []
        for name in names:
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"{role}: every window must name an experiment YAML file")
            source = (path.parent / name).resolve()
            experiment = cli.yaml_mapping(source)
            seq = experiment.get("sequence")
            if not isinstance(seq, str) or not seq or Path(seq).name != seq or seq in {".", ".."}:
                raise ValueError(f"{source}: sequence must be one directory name")
            if seq in seen:
                raise ValueError(f"benchmark splits need distinct sequences; {seq} appears in {seen[seq]} and {role}")
            seen[seq] = role
            cli.seconds(experiment, "start_seconds", 0, zero=True)
            for key in ("warmup_seconds", "duration_seconds", "step_seconds"):
                cli.seconds(experiment, key)
            windows[role].append(Window(seq, source, cli.content_hash(source)))

    return {
        "purpose": purpose,
        "seeds": seeds,
        "training_timesteps": steps,
        "fixed_leaf_candidates_m": candidates,
        "fixed_leaf_m": baseline,
        "validation_repeats": validation_repeats,
        "test_repeats": test_repeats,
    }, windows


def _preflight(paths, windows):
    from .cli import experiment_setup

    setups = {}
    seen_paths = {}
    seen_fingerprints = {}
    for window in windows:
        try:
            setup = experiment_setup(paths, window.source)
        except (OSError, RuntimeError, ValueError) as error:
            raise ValueError(f"{window.sequence}: cannot prepare benchmark window {window.source}: {error}") from error
        manifest = setup[1]
        if manifest.sequence_id != window.sequence:
            raise ValueError(f"{window.source} changed sequence during preflight")
        for seen, key in ((seen_paths, manifest.raw_root.resolve()), (seen_fingerprints, manifest.fingerprint)):
            if key in seen:
                raise ValueError(f"benchmark inputs alias the same dataset: {seen[key]} and {window.sequence}")
            seen[key] = window.sequence
        setups[window.sequence] = setup
    return setups


def _measurements(record, run_dir):
    score = record["score"]
    values = {
        key: float(score[key]) for key in ("ape_rmse_m", "sample_coverage", "interval_coverage")
    }
    if not (math.isfinite(values["ape_rmse_m"]) and values["ape_rmse_m"] >= 0):
        raise ValueError("invalid absolute pose error")
    if not all(0 <= values[key] <= 1 for key in ("sample_coverage", "interval_coverage")):
        raise ValueError("invalid trajectory coverage")
    estimate = (run_dir / record["estimate"]).resolve()
    if run_dir not in estimate.parents:
        raise ValueError("trajectory path is outside the run")
    weighted = []
    counts = []
    with estimate.with_name("steps.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            step = json.loads(line)
            if step["step"] == 0:  # The reset record covers warmup.
                continue
            count, processing = step["processing_samples"], step["processing_s"]
            if (type(count) is not int or count < 1 or type(processing) not in (float, int)
                    or not math.isfinite(processing) or processing < 0):
                raise ValueError("invalid mapping-stage sample count or timing")
            weighted.append(processing * count)
            counts.append(count)
    if not counts:
        raise ValueError("no scored mapping-stage samples")
    return {
        **values,
        "mapping_processing_mean_ms": 1e3 * math.fsum(weighted) / sum(counts),
        "mapping_processing_samples": sum(counts),
    }


def _run_job(paths, root, experiment, setup, job, mode, seed, **options):
    from . import cli

    job_root = root / "runs" / job
    result = {"status": "failed", "mode": mode, "seed": seed, "record": None, "metrics": None}
    began = time.monotonic()
    try:
        cli.execute({**paths, "runs": job_root}, experiment, mode, seed=seed, setup=setup, **options)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        result["failure"] = str(error) or type(error).__name__
    result["wall_seconds"] = time.monotonic() - began
    try:
        records = list(job_root.glob("*/run.json"))
        if len(records) != 1:
            raise ValueError("expected one run record under the job directory")
        path = records[0].resolve()
        result["record"] = str(path.relative_to(root))
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("status") != "ok":
            result["failure"] = record.get("failure") or result.get("failure") or "run failed"
            result["failure_kind"] = record.get("failure_kind")
            return result
        if "failure" in result:
            return result
        if mode == "train":
            checkpoint = Path(record["training"]["checkpoint"]).resolve(strict=True)
            if not checkpoint.is_dir() or path.parent not in checkpoint.parents:
                raise ValueError("checkpoint is outside the training run")
            result["checkpoint"] = str(checkpoint.relative_to(root))
            actual_steps = record["training"]["timesteps"]
            if actual_steps != options["timesteps"]:
                raise ValueError("training performed a different number of transitions than planned")
            result["training_timesteps"] = actual_steps
        else:
            result["metrics"] = _measurements(record, path.parent)
            if mode == "policy":
                result["checkpoint_sha256"] = record["checkpoint_sha256"]
        result["status"] = "ok"
    except (OSError, ValueError, TypeError, KeyError) as error:
        result.setdefault("failure", str(error))
    return result


def _choose_fixed(root, results, expected):
    eligible = []
    for leaf, jobs in results.items():
        if len(jobs) == expected and all(job["status"] == "ok" for job in jobs):
            eligible.append((mean(job["metrics"]["ape_rmse_m"] for job in jobs), leaf))
    if not eligible:
        raise ValueError("no fixed leaf completed every validation run")
    routes = {}
    for jobs in results.values():
        for job in jobs:
            if job["status"] == "ok":
                routes.setdefault(job["sequence"], []).append(root / job["record"])
    for paths in routes.values():
        compare_runs(paths)
    return min(eligible)[1]


def _evaluate_pair(paths, root, experiment, setup, checkpoints, leaf, seed, repeat, route_index):
    sequence = setup[1].sequence_id
    prefix = f"test-{sequence}-seed-{seed}-rep-{repeat}"
    pair = {"sequence": sequence, "seed": seed, "repeat": repeat, "delta": None}
    # Alternate execution order within the matched pairs.
    order = ("policy", "fixed") if (route_index + repeat) % 2 else ("fixed", "policy")
    for mode in order:
        if mode == "policy" and checkpoints[seed]["status"] != "ok":
            pair[mode] = {"status": "skipped", "failure": "training did not produce a checkpoint"}
            continue
        options = {"leaf": leaf} if mode == "fixed" else {"checkpoint": root / checkpoints[seed]["checkpoint"]}
        pair[mode] = _run_job(paths, root, experiment, setup, f"{prefix}-{mode}", mode, seed, **options)
    fixed, policy = pair["fixed"], pair["policy"]
    if fixed["status"] == policy["status"] == "ok":
        try:
            compare_runs([root / fixed["record"], root / policy["record"]])
        except ReportError as error:
            pair["comparison_error"] = str(error)
        else:
            pair["delta"] = {
                key: policy["metrics"][key] - fixed["metrics"][key]
                for key in ("ape_rmse_m", "mapping_processing_mean_ms", "sample_coverage", "interval_coverage")
            }
    return pair


def _summarize(seeds, pairs):
    paired = [pair for pair in pairs if pair["delta"] is not None]
    metrics = ("ape_rmse_m", "mapping_processing_mean_ms", "sample_coverage", "interval_coverage")
    by_seed = {}
    for seed in seeds:
        matches = [pair["delta"] for pair in paired if pair["seed"] == seed]
        by_seed[str(seed)] = {
            "matched_pairs": len(matches),
            "mean_delta": {key: mean(delta[key] for delta in matches) for key in metrics} if matches else None,
        }
    seed_means = [item["mean_delta"] for item in by_seed.values() if item["mean_delta"] is not None]
    return {
        "pairs_planned": len(pairs),
        "pairs_matched": len(paired),
        "pairs_incompatible": sum("comparison_error" in pair for pair in pairs),
        "runs": {
            mode: {status: sum(pair[mode]["status"] == status for pair in pairs)
                   for status in ("ok", "failed", "skipped")}
            for mode in ("fixed", "policy")
        },
        "by_seed": by_seed,
        "mean_delta_across_seeds": {key: mean(item[key] for item in seed_means) for key in metrics} if seed_means else None,
        "stdev_delta_across_seeds": (
            {key: stdev(item[key] for item in seed_means) for key in metrics} if len(seed_means) > 1 else None
        ),
    }


def run_benchmark(paths, spec_file, *, plan_only=False):
    """Execute a versioned study and preserve the record after each attempt."""
    from . import cli
    import yaml

    spec_path = Path(spec_file).resolve()
    initial_digest = cli.content_hash(spec_path)
    plan, roles = _load_spec(spec_path)
    planned = {
        **plan,
        "schema_version": 1,
        "spec_sha256": initial_digest,
        "roles": {
            role: [{"sequence": window.sequence, "sha256": window.digest} for window in windows]
            for role, windows in roles.items()
        },
        "status": "planned",
    }
    if plan_only:
        return planned
    windows = [window for group in roles.values() for window in group]
    setups = _preflight(paths, windows)
    base_parameters_hash = cli.content_hash(paths["parameters"])
    root = cli.run_location(paths["runs"], "benchmark").resolve()
    snapshot = root / "protocol"
    snapshot.mkdir()
    (snapshot / "original-benchmark.yaml").write_bytes(spec_path.read_bytes())
    if cli.content_hash(snapshot / "original-benchmark.yaml") != initial_digest:
        raise ValueError("benchmark spec changed during preflight")
    experiments = {}
    for role, group in roles.items():
        for index, window in enumerate(group):
            copy = snapshot / role / f"{window.sequence}.yaml"
            copy.parent.mkdir(exist_ok=True)
            copy.write_bytes(window.source.read_bytes())
            if cli.content_hash(copy) != window.digest:
                raise ValueError(f"{window.source} changed during preflight")
            experiments[window.sequence] = copy
            planned["roles"][role][index].update({
                "file": str(copy.relative_to(root)),
                "dataset_fingerprint": setups[window.sequence][1].fingerprint,
            })

    portable_spec = cli.yaml_mapping(snapshot / "original-benchmark.yaml")
    portable_spec["training"] = Path(planned["roles"]["training"][0]["file"]).relative_to("protocol").as_posix()
    for role in ("validation", "test"):
        portable_spec[role] = [Path(item["file"]).relative_to("protocol").as_posix() for item in planned["roles"][role]]
    (snapshot / "benchmark.yaml").write_text(yaml.safe_dump(portable_spec), encoding="utf-8")

    # Use a saved parameter file so later changes to the original cannot alter a study.
    parameters = snapshot / "slam-parameters.yaml"
    parameters.write_bytes(paths["parameters"].read_bytes())
    if cli.content_hash(parameters) != base_parameters_hash:
        raise ValueError("SLAM parameters changed during preflight")
    paths = {**paths, "parameters": parameters}
    report = {
        **planned, "status": "running", "run": str(root),
        "slam_parameters_sha256": base_parameters_hash,
        "validation": {}, "training": {}, "test": {}, "summary": {},
    }
    report_path = root / "benchmark.json"

    def save():
        cli.write_json(report_path, report)

    save()
    try:
        baseline = plan["fixed_leaf_m"]
        if roles["validation"]:
            validation_results = {}
            for leaf_index, leaf in enumerate(plan["fixed_leaf_candidates_m"]):
                jobs = validation_results[leaf] = []
                report["validation"][str(leaf)] = jobs
                for window in roles["validation"]:
                    for repeat in range(plan["validation_repeats"]):
                        seq = window.sequence
                        job = _run_job(paths, root, experiments[seq], setups[seq],
                                       f"validation-{seq}-leaf-{leaf_index}-rep-{repeat}", "fixed", 0, leaf=leaf)
                        jobs.append({**job, "sequence": seq, "repeat": repeat})
                        save()
            baseline = _choose_fixed(root, validation_results, len(roles["validation"]) * plan["validation_repeats"])
        report["fixed_leaf_m"] = baseline
        report["baseline_selection"] = "validation_mean_ape_rmse" if roles["validation"] else "predefined_pilot"
        save()

        train = roles["training"][0].sequence
        checkpoints = {}
        for seed in plan["seeds"]:
            checkpoints[seed] = _run_job(
                paths, root, experiments[train], setups[train], f"train-seed-{seed}", "train", seed,
                timesteps=plan["training_timesteps"], smoke=plan["purpose"] == "pilot",
            )
            report["training"][str(seed)] = checkpoints[seed]
            save()
        for index, window in enumerate(roles["test"]):
            seq = window.sequence
            pairs = report["test"][seq] = []
            for seed_index, seed in enumerate(plan["seeds"]):
                for repeat in range(plan["test_repeats"]):
                    pairs.append(_evaluate_pair(paths, root, experiments[seq], setups[seq],
                                                checkpoints, baseline, seed, repeat, index + seed_index))
                    save()
            report["summary"][seq] = _summarize(plan["seeds"], pairs)
        complete = (
            all(job["status"] == "ok" for jobs in report["validation"].values() for job in jobs)
            and all(item["pairs_matched"] == item["pairs_planned"] for item in report["summary"].values())
        )
        report["status"] = "ok" if complete else "incomplete"
    except KeyboardInterrupt:
        report["status"] = "interrupted"
        raise
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
        report["status"] = "incomplete"
        report["failure"] = str(error)
    finally:
        save()
    return report
