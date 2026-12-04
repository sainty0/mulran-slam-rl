# Reinforcement learning for LiDAR SLAM

Replay MulRan through SC-LIO-SAM and compare fixed mapping voxel sizes with a PPO controller. The controller changes `mappingSurfLeafSize`. Every scored run records the trajectory, effective parameters, coverage, and the sources used for scoring.

## Quickstart

The supported Docker targets are Apple Silicon (`linux/arm64`) and x86-64 Linux (`linux/amd64`). Use Docker with Compose v2 and obtain the recordings from [MulRan](https://sites.google.com/view/mulran-pr/download).

1. From the repository root, initialize the estimator.

   ```bash
   git submodule update --init ros_ws/src/SC-LIO-SAM
   ```

2. Put the path to your MulRan folder in `.env`. The folder can contain named sequences or be a single sequence directory. Each sequence needs the original `sensor_data` layout and either `global_pose.csv` or `<sequence>_gt.tum`. Compose gives the container read-only access to the recordings.

   ```dotenv
   MULRAN_ROOT=/path/to/MulRan
   SLAM_RUNS_ROOT=./runs
   ```

3. Build the image, check the setup, and replay a short interval.

   ```bash
   docker compose build
   docker compose run --rm thesis
   docker compose run --rm thesis slam-rl prepare --sequence KAIST01 --allow-missing-scans
   docker compose run --rm thesis slam-rl replay --experiment configs/experiments/kaist_smoke.yaml --manifest /runs/prepared/KAIST01.json --leaf 0.4
   ```

The setup check prints `"status": "ok"`. Replay prints its run directory and a score with finite `ape_rmse_m` and coverage fields. The run contains `run.json`, a reference trajectory, and per-episode ROS logs and action measurements. The sample explicitly allows known gaps in KAIST01. Preparation reads the original `ouster_front_stamp.csv`, `gps.csv`, and `xsens_imu.csv`. Run `prepare` again after changing the dataset or upgrading from the old merged index.

On Linux, set `SLAM_USER` to your numeric UID and GID if you want host-owned output. On Docker Desktop installations with the classic builder available, `DOCKER_BUILDKIT=0 COMPOSE_BAKE=false docker compose build` is a fallback for stalled base-image metadata resolution.

## Benchmark

Check a split and view the planned work before starting ROS.

```bash
docker compose run --rm thesis slam-rl benchmark --spec configs/benchmark/pilot.yaml --plan
docker compose run --rm thesis slam-rl benchmark --spec configs/benchmark/pilot.yaml
```

The pilot runs short training on KAIST01 and tests on Riverside01. Use the research spec for validation-selected fixed baselines and multiple held-out drives. The [benchmark guide](docs/benchmark.md) describes the splits, seed handling, and output measures.

For recorded comparisons, use `slam-rl score --run PATH` to rescore one run and `slam-rl report RUN1 RUN2 --plot OUTPUT` to produce a matched comparison. Mapping processing time measures the mapping callback. Benchmark wall time includes startup, replay, and cleanup. Use native host timings when comparing computational performance.

For a clean release build, record the source revision and image ID with the runs.

```bash
SLAM_SOURCE_REVISION="$(git rev-parse HEAD)" docker compose build
export SLAM_IMAGE_ID="$(docker image inspect "$(docker compose config --images)" --format '{{.Id}}')"
```

Images record resolved OS and Python package versions. The learning environment uses `dependencies/runtime-py38.lock`. The image retains ROS Noetic so thesis runs can be reproduced in their original middleware. Noetic reached end of life in May 2025. [ROS Noetic status](https://index.ros.org/r/ros_comm)

## Development and history

- `src/slam_rl` contains experiment control, learning, scoring, and reporting.
- `ros_ws/src` contains the MIT replay node, the metrics package, and the pinned SC-LIO-SAM submodule. Docker builds the workspace as a unit.
- `tests` covers Python contracts and a generated [full-stack replay and checkpoint fixture](tests/integration/README.md).
- `containers/legacy` and the [historical workflow](docs/legacy-workflow.md) document the archived tools. Keep thesis drafts, raw recordings, and run artifacts outside code commits.

For host-side development with Python 3.12, install with `python -m pip install -e '.[score,learn,ros,test]'` and run `python -m pytest`.

## License

The [MIT License](LICENSE) covers project-authored code. Third-party code is subject to its upstream terms. See the [LIO-RF license](liorf/LICENSE), the Git submodules' notices, and the GPL-3.0 upstream reference in the [historical checkpoint adapter](src/slam_rl/legacy_checkpoint.py).
