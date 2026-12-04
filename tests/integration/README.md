# Generated ROS integration test

The fixture raycasts a moving Ouster-shaped sensor inside a synthetic room.
It writes ground truth, IMU, GPS, and scans in the layout expected by the
installed MulRan adapter.

Run this from the repository root.

```sh
git submodule update --init -- ros_ws/src/SC-LIO-SAM
docker build -f containers/Dockerfile -t thesis-ci .
work=$(mktemp -d /tmp/slam-smoke.XXXXXX)
work=$(cd "$work" && pwd -P)
docker run --rm --init \
  -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  --env "SLAM_IMAGE_ID=$(docker image inspect thesis-ci --format '{{.Id}}')" \
  --mount "type=bind,source=$PWD/tests/integration,target=/integration,readonly" \
  --mount "type=bind,source=$work,target=/artifacts" \
  thesis-ci python /integration/smoke.py /artifacts
```

The test runs the regular replay, score, train, and evaluate commands. A
successful run writes `smoke-summary.json`. If a command fails, inspect
`run.json` and the episode's `stack.log`, `player.log`, and `steps.jsonl`.
