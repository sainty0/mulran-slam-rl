# Reinforcement learning for LiDAR SLAM

The thesis pipeline replays MulRan through SC-LIO-SAM and evaluates a fixed mapping surf voxel size or a PPO controller that adjusts it during playback. The experiment CLI has one dataset configuration and produces per-run records with the replay interval, effective settings, timing, trajectories, and scores.

## Quick start on Mac and Linux

Install Docker with Compose v2. Initialize the estimator and player submodules from the repository root:

```bash
git submodule update --init ros_ws/src/SC-LIO-SAM ros_ws/src/file_player_mulran
```

Copy `.env.example` to `.env` if your dataset and output roots differ from `./mulran` and `./runs`. Each sequence needs the MulRan `sensor_data` layout and either `global_pose.csv` or `<sequence>_gt.tum`. The dataset mount is read-only. Prepared data and run artifacts go in the output mount.

The dataset can live anywhere Docker can mount it. Set `MULRAN_ROOT` to the parent of the sequence directories, or to one sequence directory for a single-drive setup. The image installs the ROS packages under `/opt/thesis_ros`, including their executables, launch files, and configs. Docker mounts the dataset and run directory when the container starts.

Both hosts use the same headless service. Select `SLAM_PLATFORM=linux/amd64` if testing x86 emulation on an Apple Silicon host. Runtime measurements depend on Docker resource limits and architecture. Record them before comparing machines. Set `SLAM_HOST_ID` in `.env` for hardware comparisons. On Linux, create the output directory and set `SLAM_USER` to your numeric UID and GID if Docker would otherwise leave artifacts owned by root.

```bash
docker compose -f compose.yaml build
docker compose -f compose.yaml run --rm thesis
docker compose -f compose.yaml run --rm thesis slam-rl prepare --sequence KAIST01 --allow-missing-scans
docker compose -f compose.yaml run --rm thesis slam-rl replay --experiment configs/experiments/kaist_smoke.yaml --manifest /runs/prepared/KAIST01.json --leaf 0.4
```

If Docker Desktop stalls while loading the pinned base-image metadata, use
`DOCKER_BUILDKIT=0 COMPOSE_BAKE=false docker compose -f compose.yaml build`
on an installation with the classic builder available.

The sample opts in to skipping missing scan files because the examined KAIST01 index references two absent scans. The default rejects missing scans. The smoke interval starts twelve seconds into the sequence and avoids both known missing input times. The command reports the run directory. Check its `run.json` and per-episode logs before using results.

`--manifest` also works with training, evaluation, and sweeps. It checks the mount, sensor CSVs, and ground truth and reuses the prepared LiDAR inventory. Regenerate it after moving or modifying the dataset. Running without it performs full preparation automatically. The player opens each LiDAR scan as playback reaches it.

```bash
docker compose -f compose.yaml run --rm thesis slam-rl score --run /runs/<baseline-run>
docker compose -f compose.yaml run --rm thesis slam-rl train --experiment configs/experiments/kaist_smoke.yaml --smoke
docker compose -f compose.yaml run --rm thesis slam-rl evaluate --experiment configs/experiments/kaist_eval.yaml --checkpoint /runs/<training-run>/checkpoints
docker compose -f compose.yaml run --rm thesis slam-rl sweep --experiment configs/experiments/kaist_eval.yaml --leaf 0.01 0.4 1.0 --replicates 3
docker compose -f compose.yaml run --rm thesis slam-rl report /runs/<first-run> /runs/<second-run> --plot /runs/comparison.png
```

Run each experiment command in its own container. The default replay uses one environment and one ROS instance. Training repeats the explicitly configured source interval. Treat a separate interval from the same drive as within-sequence evaluation. Use experiment files for benchmarks and keep the exact scorer and hardware settings with the run record.

Evaluation accepts the training run's `checkpoints` directory or a specific versioned bundle. To evaluate a trusted historical `.pth`, expose the model and its adjacent `_rms.npz` sidecar to the container, then pass `--checkpoint`, `--trust-checkpoint`, and `--legacy-bounds MIN MAX` with the original action bounds in meters. The result measures that policy under the current replay and scoring protocol.

## Layout and development

- `src/slam_rl` contains the CLI, data loading, replay controller, learning, scoring, and reporting.
- `configs` defines data roots and experiment intervals. `containers/Dockerfile` builds the headless ROS runtime and the Python environment from the pinned requirements in `dependencies`.
- `ros_ws/src` is the Catkin source tree. It contains the MulRan player and SC-LIO-SAM submodules and the first-party `metric_pkg` package. Docker copies this directory as a unit, and Catkin discovers the packages by their `package.xml` files.
- `tests` covers the Python contracts without ROS. The file-player submodule has native parser tests and a separate controlled ROS replay check.
- Keep manuscript drafts, proposals, recorded data, and experiment artifacts outside the code checkout. `MULRAN_ROOT` and `SLAM_RUNS_ROOT` select the input and output locations.

For host-side development, use Python 3.12 and install with `python -m pip install -e '.[score,learn,ros,test]'`. Run `python -m pytest`. CLI help, data preparation, scoring, and reporting can run without ROS. The Docker image uses a separately pinned learning environment on the ROS host image.

The [historical workflow](docs/legacy-workflow.md) documents the older shell runners and tools. Use it together with the original configuration and checkpoints when reconstructing an earlier experiment.

For source distribution, use a code-only snapshot with clean history. A checkout needs the SC-LIO-SAM and MulRan player commits identified by its submodule pins. The default headless image and the legacy ROS 1 image use the same GTSAM build stage.

## License

The [MIT License](LICENSE) covers project-authored code. Third-party code is subject to its upstream terms. See the [LIO-RF license](liorf/LICENSE), the Git submodules' notices, and the GPL-3.0 upstream reference in the [historical checkpoint adapter](src/slam_rl/legacy_checkpoint.py).
