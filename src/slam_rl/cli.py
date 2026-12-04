"""Command line for reproducible MulRan experiments."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from uuid import uuid4

from . import data
from .scoring import METRIC_DEFINITION, score_trajectory

NS = 1_000_000_000
MAPPING_LEAF = "mappingSurfLeafSize"


def yaml_mapping(path):
    import yaml

    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    return value


def local_path(config, values, key, env=None):
    value = os.environ.get(env) if env else None
    value = value or values.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{config}: missing {key}")
    return (config.parent / Path(value).expanduser()).resolve()


def read_config(config):
    config = config.resolve()
    values = yaml_mapping(config)
    return {
        "dataset": local_path(config, values, "dataset_root", "MULRAN_ROOT"),
        "runs": local_path(config, values, "runs_root", "SLAM_RUNS_ROOT"),
        "parameters": local_path(config, values, "slam_parameters"),
    }


def write_json(path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def content_hash(path):
    with path.open("rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


def git_revision(directory):
    try:
        return subprocess.check_output(
            ["git", "-C", str(directory), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL, text=True, timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def machine_info():
    info = {"host_id": os.environ.get("SLAM_HOST_ID") or None,
            "system": platform.system(), "machine": platform.machine(),
            "image_platform": os.environ.get("SLAM_IMAGE_PLATFORM"), "logical_cpus": os.cpu_count()}
    for key, name in [("cpu_quota", "cpu.max"), ("memory_limit", "memory.max")]:
        path = Path("/sys/fs/cgroup") / name
        if path.is_file():
            info[key] = path.read_text().strip()
    return info


def preparation(paths, experiment, ground_truth=None, manifest_path=None):
    seq = experiment.get("sequence")
    if not isinstance(seq, str) or not seq or Path(seq).name != seq or seq in (".", ".."):
        raise ValueError("sequence must be one directory name")
    ground_truth = ground_truth or experiment.get("ground_truth")
    options = dict(
        ground_truth=ground_truth,
        allow_missing_scans=boolean_option(experiment, "allow_missing_scans", False),
    )
    if manifest_path is not None:
        return data.reuse_sequence_manifest(manifest_path, paths["dataset"], seq, **options)
    return data.prepare_sequence(seq, paths["dataset"], paths["runs"] / "prepared", **options)


def boolean_option(values, key, default):
    value = values.get(key, default)
    if type(value) is not bool:
        raise ValueError(f"{key} must be true or false")
    return value


def seconds(values, key, default=None, zero=False):
    value = values.get(key, default)
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (value == 0 and not zero):
        raise ValueError(f"{key} must be a finite {'nonnegative' if zero else 'positive'} number")
    ns = Decimal(str(value)) * NS
    if ns != ns.to_integral_value():
        raise ValueError(f"{key} must resolve to whole nanoseconds")
    return int(ns)


def prepare_interval(paths, experiment, manifest):
    from .runtime import ReplaySpec
    from .scoring import read_tum

    gt = read_tum(manifest.ground_truth)
    start = manifest.start_ns + seconds(experiment, "start_seconds", 0, zero=True)
    scored = start + seconds(experiment, "warmup_seconds")
    end = scored + seconds(experiment, "duration_seconds")
    if start < gt[0].timestamp_ns or end > min(gt[-1].timestamp_ns, manifest.end_ns + 1):
        raise ValueError("selected replay interval exceeds dataset/ground-truth overlap")
    max_gap = seconds(experiment, "max_gt_gap_seconds", 0.5)
    return ReplaySpec(
        sequence_id=manifest.sequence_id, dataset_root=manifest.raw_root,
        ground_truth=manifest.ground_truth, parameters=paths["parameters"],
        start_ns=start, scored_start_ns=scored, end_ns=end,
        step_ns=seconds(experiment, "step_seconds"), rate=float(experiment.get("rate", 1)),
        max_lag_ns=seconds(experiment, "max_odometry_lag_seconds", 2),
        max_gt_gap_ns=max_gap,
        allow_missing_scans=boolean_option(experiment, "allow_missing_scans", False),
        warmup_leaf_m=float(experiment.get("warmup_leaf_m", 0.4)),
    )


def run_location(root, mode):
    slug = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + mode + "-" + uuid4().hex[:8]
    result = root / slug
    result.mkdir(parents=True)
    return result


def doctor(paths, ros):
    missing = [str(paths[key]) for key in ("dataset", "parameters") if not paths[key].exists()]
    if ros:
        missing += [name for name in ("roslaunch", "rosrun", "rosparam", "rospack") if not shutil.which(name)]
    if missing:
        raise ValueError("missing prerequisites: " + ", ".join(missing))
    data.read_slam_parameters(paths["parameters"])
    paths["runs"].mkdir(parents=True, exist_ok=True)
    if not os.access(paths["runs"], os.W_OK):
        raise ValueError(f"run directory is not writable: {paths['runs']}")
    if ros:
        for package in ("lio_sam", "slam_rl_player", "metric_pkg", "rosbridge_server"):
            subprocess.run(["rospack", "find", package], capture_output=True, check=True, timeout=10)
    return {**{key: str(value) for key, value in paths.items()}, "host": machine_info(), "status": "ok"}


def experiment_setup(paths, experiment_file, manifest_path=None):
    experiment = yaml_mapping(experiment_file)
    manifest = preparation(paths, experiment, manifest_path=manifest_path)
    spec = prepare_interval(paths, experiment, manifest)
    coverage = experiment.get("minimum_coverage", 0.8)
    if type(coverage) not in (float, int) or not 0 < coverage <= 1:
        raise ValueError("minimum_coverage must be greater than zero and at most one")
    return experiment, manifest, spec, coverage


def execute(paths, experiment_file, mode, *, leaf=None, checkpoint=None, seed=0, timesteps=128, smoke=False,
            setup=None, manifest_path=None, legacy_bounds=None, legacy_normalizer=None, trust_checkpoint=False):
    from dataclasses import replace
    from .runtime import LiveBackend, ReplayError

    experiment, manifest, spec, minimum_coverage = setup or experiment_setup(paths, experiment_file, manifest_path)
    if leaf is not None and (not math.isfinite(leaf) or leaf <= 0):
        raise ValueError("leaf must be a positive finite size in meters")
    if mode != "fixed" and checkpoint is not None and not checkpoint.exists():
        raise ValueError(f"checkpoint does not exist: {checkpoint}")
    legacy = checkpoint is not None and checkpoint.suffix.lower() == ".pth"
    if legacy and (mode != "policy" or legacy_bounds is None or not trust_checkpoint):
        raise ValueError("historical evaluation requires --legacy-bounds MIN MAX and --trust-checkpoint")
    if not legacy and (legacy_bounds is not None or legacy_normalizer is not None or trust_checkpoint):
        raise ValueError("legacy checkpoint options require a historical .pth file")
    # All conditions run the same warmup; fixed and policy behavior begins at scored_start_ns.
    options = data.read_slam_parameters(paths["parameters"], overrides={MAPPING_LEAF: spec.warmup_leaf_m})
    output = run_location(paths["runs"], mode)
    params = output / "requested-params.yaml"
    data.write_slam_parameters(params, options)
    truth = output / "reference.tum"
    shutil.copyfile(spec.ground_truth, truth)
    spec = replace(spec, parameters=params, ground_truth=truth)
    source_directory = Path(__file__).resolve().parents[2]
    image_hash = Path("/project/build-source.sha256")
    environment_files = {}
    for path in sorted(Path("/project/provenance").glob("*")):
        if path.is_file():
            target = output / path.name
            shutil.copyfile(path, target)
            environment_files[target.name] = content_hash(target)
    record = {
        "schema_version": 1, "run_id": output.name, "status": "running",
        "mode": mode, "parameter": MAPPING_LEAF, "parameters": options["lio_sam"],
        "fixed_leaf_m": leaf, "sequence_id": spec.sequence_id,
        "dataset_fingerprint": manifest.fingerprint, "ground_truth": truth.name,
        "ground_truth_sha256": content_hash(truth),
        "start_ns": spec.scored_start_ns, "end_ns": spec.end_ns,
        "replay_start_ns": spec.start_ns, "rate": spec.rate,
        "metric_definition": METRIC_DEFINITION, "max_gap_ns": spec.max_gt_gap_ns,
        "seed": seed, "hardware": machine_info(),
        "checkpoint": str(checkpoint) if checkpoint else None,
        "source": {
            name: git_revision(source_directory / relative)
            for name, relative in {
                ".": ".",
                "SC-LIO-SAM": "ros_ws/src/SC-LIO-SAM",
                "rl_vo": "rl_vo",
            }.items()
        },
        "image_source_sha256": image_hash.read_text().strip() if image_hash.is_file() else None,
        "image_id": os.environ.get("SLAM_IMAGE_ID") or None,
        "image_source_revision": os.environ.get("SLAM_SOURCE_REVISION") or None,
        "environment_sha256": environment_files,
        "experiment_sha256": content_hash(experiment_file),
        "parameters_sha256": content_hash(params),
        "experiment": experiment,
    }
    if mode == "fixed":
        record["parameters"] = {**record["parameters"], MAPPING_LEAF: leaf}
    write_json(output / "run.json", record)
    backend = None
    try:
        backend = LiveBackend(spec, output)
        if mode == "train":
            from .learning import train

            result = train(
                backend, output / "checkpoints", total_timesteps=32 if smoke else timesteps,
                n_steps=16 if smoke and checkpoint is None else None,
                batch_size=16 if smoke and checkpoint is None else None, seed=seed, resume=checkpoint,
            )
            record["training"] = result
        elif mode == "policy":
            if legacy:
                from .legacy_checkpoint import evaluate_legacy

                stats = legacy_normalizer or checkpoint.with_name(checkpoint.stem + "_rms.npz")
                record["checkpoint_sha256"] = content_hash(checkpoint)
                record["legacy_normalizer_sha256"] = content_hash(stats)
                record["legacy_bounds_m"] = list(legacy_bounds)
                record["evaluation"] = evaluate_legacy(
                    backend, checkpoint, stats, min_leaf_m=legacy_bounds[0], max_leaf_m=legacy_bounds[1],
                    confirm_trusted=True, seed=seed,
                )
            else:
                from .learning import checkpoint_metadata, evaluate

                bundle, _ = checkpoint_metadata(checkpoint)
                record["checkpoint"] = str(bundle)
                record["checkpoint_sha256"] = content_hash(bundle / "manifest.json")
                record["evaluation"] = evaluate(backend, bundle, seed=seed)
            if record["evaluation"]["status"] != "completed":
                status = record["evaluation"]["status"]
                raise ReplayError(f"policy playback ended with status {status}", kind=status)
        else:
            snap = backend.reset(seed=seed)
            while snap.status == "running":
                snap = backend.step(leaf, episode_id=snap.episode_id, step=snap.step + 1)
            if snap.status != "completed":
                raise ReplayError(f"fixed playback ended with status {snap.status}", kind=snap.status)
        backend.close()
        if mode != "train":
            if backend.directory is None:
                raise RuntimeError("evaluation did not write an episode")
            estimate = backend.directory / "estimate.tum"
            record["estimate"] = str(estimate.relative_to(output))
            record["estimate_sha256"] = content_hash(estimate)
            record["score"] = score_run(output, record)
            if min(record["score"][key] for key in ("interval_coverage", "sample_coverage")) < minimum_coverage:
                raise ReplayError("trajectory coverage fell below the experiment threshold", kind="coverage")
        record["status"] = "ok"
    except BaseException as error:
        record["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        record["failure"] = str(error) or type(error).__name__
        record["failure_kind"] = "interrupted" if record["status"] == "interrupted" else (
            error.kind if isinstance(error, ReplayError) else type(error).__name__
        )
        print(f"Run recorded at {output}", file=sys.stderr)
        raise
    finally:
        try:
            if backend is not None:
                backend.close()
        finally:
            write_json(output / "run.json", record)
    return {"run": str(output), "status": record["status"], "score": record.get("score")}


def score_run(run, record=None):
    record = record if record is not None else json.loads((run / "run.json").read_text())
    score = score_trajectory(
        run / record["estimate"], run / record["ground_truth"], start_ns=record["start_ns"],
        end_ns=record["end_ns"], max_gap_ns=record["max_gap_ns"],
    )
    return {**asdict(score), "sample_coverage": score.sample_coverage}


def parser():
    root = argparse.ArgumentParser(prog="slam-rl")
    commands = root.add_subparsers(dest="command", required=True)

    def command(name, help_text, config=False):
        child = commands.add_parser(name, help=help_text)
        if config:
            child.add_argument("--config", type=Path, default=Path("configs/container.yaml"))
        return child

    command("doctor", "check dataset, configuration and runtime", True).add_argument("--ros", action="store_true")
    prepare = command("prepare", "validate and index a MulRan sequence", True)
    prepare.add_argument("--sequence", required=True)
    prepare.add_argument("--allow-missing-scans", action="store_true")
    prepare.add_argument("--ground-truth", type=Path)
    replay = command("replay", "run a fixed mapping voxel size", True)
    replay.add_argument("--leaf", type=float, required=True)
    train = command("train", "train a policy using the shared replay runtime", True)
    train.add_argument("--smoke", action="store_true")
    train.add_argument("--timesteps", type=int, default=4096)
    train.add_argument("--resume", type=Path)
    evaluate = command("evaluate", "run a deterministic checkpoint over a full interval", True)
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--legacy-bounds", type=float, nargs=2, metavar=("MIN", "MAX"))
    evaluate.add_argument("--legacy-normalizer", type=Path)
    evaluate.add_argument("--trust-checkpoint", action="store_true", help="allow deserialization of a trusted .pth")
    sweep = command("sweep", "repeat fixed-voxel comparisons", True)
    sweep.add_argument("--leaf", type=float, nargs="+", required=True)
    sweep.add_argument("--replicates", type=int, default=1)
    benchmark = command("benchmark", "train and compare on disjoint MulRan sequences", True)
    benchmark.add_argument("--spec", type=Path, required=True)
    benchmark.add_argument("--plan", action="store_true", help="validate and show the experiment plan without ROS")
    for child in (replay, train, evaluate, sweep):
        child.add_argument("--experiment", type=Path, required=True)
        child.add_argument("--manifest", type=Path, help="reuse a manifest written by prepare")
        child.add_argument("--seed", type=int, default=0)
    command("score", "independently score a recorded trajectory").add_argument("--run", type=Path, required=True)
    report = command("report", "compare matching runs")
    report.add_argument("runs", type=Path, nargs="+")
    report.add_argument("--output", type=Path)
    report.add_argument("--plot", type=Path, help="render the validated comparison and save its input summary")
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        paths = read_config(args.config) if hasattr(args, "config") else None
        if args.command == "doctor":
            result = doctor(paths, args.ros)
        elif args.command == "prepare":
            ground_truth = args.ground_truth.resolve() if args.ground_truth else None
            result = asdict(preparation(paths, vars(args), ground_truth))
            result["manifest_path"] = paths["runs"] / "prepared" / f"{args.sequence}.json"
        elif args.command == "score":
            result = score_run(args.run)
        elif args.command == "benchmark":
            from .benchmark import run_benchmark

            result = run_benchmark(paths, args.spec, plan_only=args.plan)
            print(json.dumps(result, indent=2, default=str, allow_nan=False))
            return int(result["status"] == "incomplete")
        elif args.command == "report":
            from .reports import compare_runs

            records = [path / "run.json" if path.is_dir() else path for path in args.runs]
            result = compare_runs(records)
            if args.plot is not None:
                from .plotting import plot_comparison

                plot_comparison(result, args.plot)
            summary_path = args.output or (args.plot.with_suffix(".json") if args.plot else None)
            if summary_path is not None:
                summary_path.parent.mkdir(parents=True, exist_ok=True)
                write_json(summary_path, result)
        elif args.command == "sweep":
            if args.replicates < 1:
                raise ValueError("replicates must be positive")
            setup = experiment_setup(paths, args.experiment, args.manifest)
            result = []
            for leaf in args.leaf:
                for rep in range(args.replicates):
                    try:
                        result.append(execute(paths, args.experiment, "fixed", leaf=leaf,
                                              seed=args.seed + rep, setup=setup))
                    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                        result.append({"status": "failed", "leaf": leaf, "replicate": rep, "reason": str(error)})
            print(json.dumps(result, indent=2, allow_nan=False))
            return int(any(run["status"] == "failed" for run in result))
        else:
            mode = {"replay": "fixed", "train": "train", "evaluate": "policy"}[args.command]
            result = execute(
                paths, args.experiment, mode, leaf=getattr(args, "leaf", None),
                checkpoint=getattr(args, "checkpoint", getattr(args, "resume", None)), seed=args.seed,
                timesteps=getattr(args, "timesteps", 128), smoke=getattr(args, "smoke", False),
                manifest_path=args.manifest,
                legacy_bounds=getattr(args, "legacy_bounds", None),
                legacy_normalizer=getattr(args, "legacy_normalizer", None),
                trust_checkpoint=getattr(args, "trust_checkpoint", False),
            )
        print(json.dumps(result, indent=2, default=str, allow_nan=False))
        return 0
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as error:
        print(f"slam-rl: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
