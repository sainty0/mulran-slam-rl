"""Exercise replay, scoring and PPO against the installed ROS stack."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from synthetic_mulran import (
    DURATION_SECONDS,
    MINIMUM_COVERAGE,
    SEQUENCE,
    STEP_SECONDS,
    WARMUP_LEAF,
    configure,
    generate,
)


FIXED_LEAF = 0.35
PARAMETERS = Path("/opt/thesis_ros/share/lio_sam/config/params_mulran.yaml")


def run_cli(command, *arguments):
    argv = ["slam-rl", command, *map(str, arguments)]
    print(f"Running slam-rl {command}", flush=True)
    result = subprocess.run(argv, capture_output=True, text=True, timeout=240)
    if result.returncode:
        print(result.stdout, file=sys.stderr)
        print(result.stderr, file=sys.stderr)
        result.check_returncode()
    return json.loads(result.stdout)


def read_json(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify_replay(result, fixed_leaf=None):
    run = Path(result["run"])
    record = read_json(run / "run.json")
    require(result["status"] == record["status"] == "ok", f"Incomplete replay in {run}")
    score = run_cli("score", "--run", run)
    require(score == result["score"] == record["score"], f"Score changed when rerun for {run}")
    require(score["matched_samples"] >= 20, f"Too few odometry samples in {run}")
    require(score["interval_coverage"] >= MINIMUM_COVERAGE, f"Too little scored interval in {run}")
    require(score["sample_coverage"] == 1.0, f"Ground truth missing for some poses in {run}")
    require(0 <= score["ape_rmse_m"] < 0.25, f"Unstable synthetic-room odometry in {run}")

    step_log, = (run / "episodes").glob("*/steps.jsonl")
    steps = [json.loads(line) for line in step_log.read_text().splitlines()]
    require(len(steps) == 1 + DURATION_SECONDS // STEP_SECONDS, f"Unexpected step count in {run}")
    require(steps[-1]["status"] == "completed", f"Replay failed to drain in {run}")
    require(
        steps[0]["source_start_ns"] == record["replay_start_ns"]
        and steps[0]["source_end_ns"] == record["start_ns"]
        and steps[-1]["source_end_ns"] == record["end_ns"],
        f"Replay bounds differ from the run record in {run}",
    )
    for index, step in enumerate(steps):
        expected_leaf = WARMUP_LEAF if index == 0 else fixed_leaf
        expected_leaf = step["requested_leaf_m"] if expected_leaf is None else expected_leaf
        require(
            math.isclose(step["requested_leaf_m"], expected_leaf, abs_tol=1e-6)
            and math.isclose(step["applied_leaf_m"], expected_leaf, abs_tol=1e-6)
            and step["processing_samples"] > 0 and step["fresh_samples"] > 0,
            f"Missing leaf acknowledgement or fresh SLAM output on step {index} in {run}",
        )
        require(
            step["source_start_ns"] <= step["odometry_ns"] <= step["published_ns"] < step["source_end_ns"]
            and (index == 0 or step["source_start_ns"] == steps[index - 1]["source_end_ns"]),
            f"Unaligned sensor and odometry timestamps on step {index} in {run}",
        )
    return run, record


def main(workspace):
    for key in ("MULRAN_ROOT", "SLAM_RUNS_ROOT"):
        os.environ.pop(key, None)
    generate(workspace / "dataset")
    config, experiment = configure(workspace, PARAMETERS)
    manifest = run_cli("prepare", "--config", config, "--sequence", SEQUENCE)["manifest_path"]
    options = ("--config", config, "--experiment", experiment, "--manifest", manifest)
    fixed_run, fixed = verify_replay(run_cli("replay", *options, "--leaf", FIXED_LEAF), FIXED_LEAF)

    training = run_cli("train", *options, "--smoke", "--seed", 7)
    training_run = Path(training["run"])
    record = read_json(training_run / "run.json")
    require(training["status"] == record["status"] == "ok", f"PPO training failed in {training_run}")
    checkpoint = Path(record["training"]["checkpoint"])
    bundle = read_json(checkpoint / "manifest.json")
    require(bundle["timesteps"] >= 32 and bundle["updates"] > 0, "PPO made no optimizer update")
    require((checkpoint / "normalizer.npz").stat().st_size > 0, "Missing saved normalizer")

    policy_run, policy = verify_replay(run_cli("evaluate", *options, "--checkpoint", checkpoint))
    require(
        Path(policy["checkpoint"]) == checkpoint and policy["evaluation"]["status"] == "completed",
        f"Policy did not complete using the trained checkpoint in {policy_run}",
    )
    summary = {
        "fixed_run": fixed_run.name,
        "training_run": training_run.name,
        "policy_run": policy_run.name,
        "fixed_ape_rmse_m": fixed["score"]["ape_rmse_m"],
        "policy_ape_rmse_m": policy["score"]["ape_rmse_m"],
        "training_timesteps": bundle["timesteps"],
        "training_updates": bundle["updates"],
    }
    (workspace / "smoke-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path, help="work directory for generated inputs and run records")
    main(parser.parse_args().workspace.resolve())
