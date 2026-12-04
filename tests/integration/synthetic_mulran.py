"""Generate a MulRan-shaped scan sequence without recorded sensor data."""

import csv
from pathlib import Path

import numpy as np
import yaml


SEQUENCE = "SYNTHETIC01"
START_NS = 1_600_000_000_000_000_000
SECOND = 1_000_000_000
IMU_PERIOD_NS = 10_000_000
SCAN_PERIOD_NS = 100_000_000
END_SECONDS = 12
WARMUP_SECONDS = 3
DURATION_SECONDS = 8
STEP_SECONDS = 1
WARMUP_LEAF = 0.4
MINIMUM_COVERAGE = 0.75
GRAVITY = 9.80511
ROOM_MIN = np.array([-12.0, -11.0, -2.0])
ROOM_MAX = np.array([15.0, 13.0, 5.0])
OBSTACLES = (
    ((-9, -5, -2), (-7, -3, 2)),
    ((-4, 3, -2), (-2.5, 5.5, 2.5)),
    ((0.5, -5, -2), (2, -3, 3)),
    ((3, 4, -2), (5, 6, 2)),
    ((6, -2, -2), (8, 0, 3)),
    ((9, 3, -2), (10, 6, 1)),
)


def pose(seconds):
    return np.array([-3.5 + 0.44 * seconds, 0.65 * np.sin(0.53 * seconds), 0.0])


def column_ordered_rays():
    """Build 1024 azimuth columns with 64 beams per column."""
    azimuth = np.linspace(-np.pi, np.pi, 1024, endpoint=False)[:, None]
    elevation = np.deg2rad(np.linspace(-16.5, 16.5, 64))[None, :]
    up = np.broadcast_to(np.sin(elevation), (1024, 64))
    return np.stack(
        (np.cos(azimuth) * np.cos(elevation), np.sin(azimuth) * np.cos(elevation), up),
        axis=-1,
    ).reshape(-1, 3)


def scan(rays, position):
    """Ray-cast a room and obstacles, then serialize little-endian XYZI."""
    nonparallel = np.abs(rays) > 1e-9
    walls = np.where(rays > 0, ROOM_MAX, ROOM_MIN)
    wall_distances = np.divide(
        walls - position, rays, out=np.full_like(rays, np.inf), where=nonparallel
    )
    distances = wall_distances.min(axis=1)
    for bounds in OBSTACLES:
        lower, upper = np.asarray(bounds) - position
        low = np.divide(lower, rays, out=np.zeros_like(rays), where=nonparallel)
        high = np.divide(upper, rays, out=np.zeros_like(rays), where=nonparallel)
        parallel_inside = (lower <= 0) & (upper >= 0)
        entry = np.where(
            nonparallel, np.minimum(low, high), np.where(parallel_inside, -np.inf, np.inf)
        ).max(axis=1)
        exit = np.where(
            nonparallel, np.maximum(low, high), np.where(parallel_inside, np.inf, -np.inf)
        ).min(axis=1)
        distances = np.minimum(distances, np.where((entry > 0) & (entry <= exit), entry, np.inf))
    points = np.empty((len(rays), 4), dtype="<f4")
    points[:, :3] = rays * distances[:, None]
    points[:, 3] = 100 / (1 + distances)
    return points


def generate(dataset):
    sequence = dataset / SEQUENCE
    sensors = sequence / "sensor_data"
    lidar = sensors / "Ouster"
    lidar.mkdir(parents=True)
    rays = column_ordered_rays()
    events = []
    with (sensors / "xsens_imu.csv").open("w", newline="") as imu_file, (
        sequence / f"{SEQUENCE}_gt.tum"
    ).open("w") as truth:
        imu = csv.writer(imu_file)
        for offset in range(0, END_SECONDS * SECOND + 1, IMU_PERIOD_NS):
            timestamp = START_NS + offset
            seconds = offset / SECOND
            position = pose(seconds)
            acceleration_y = -0.65 * 0.53**2 * np.sin(0.53 * seconds)
            # Quaternion, Euler angles, gyroscope, acceleration, magnetometer.
            imu.writerow(
                (timestamp, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, acceleration_y, GRAVITY, 0, 0, 0)
            )
            events.append((timestamp, "imu"))
            whole, nanos = divmod(timestamp, SECOND)
            x, y, z = position
            truth.write(f"{whole}.{nanos:09d} {x:.9f} {y:.9f} {z:.9f} 0 0 0 1\n")
            if offset % SCAN_PERIOD_NS == 0 and offset > 0:
                scan(rays, position).tofile(lidar / f"{timestamp}.bin")
                events.append((timestamp, "ouster"))
    with (sensors / "gps.csv").open("w", newline="") as gps_file:
        gps = csv.writer(gps_file)
        for seconds in range(END_SECONDS + 1):
            timestamp = START_NS + seconds * SECOND
            gps.writerow((timestamp, 12, 34, 0, 10, 0, 0, 0, 10, 0, 0, 0, 10))
            events.append((timestamp, "gps"))
    with (sensors / "data_stamp.csv").open("w", newline="") as index:
        csv.writer(index).writerows(sorted(events))
    with (sensors / "ouster_front_stamp.csv").open("w", newline="") as index:
        csv.writer(index).writerows((stamp,) for stamp, sensor in events if sensor == "ouster")


def configure(workspace, parameters):
    """Use unit extrinsics for the generated vehicle in the standard estimator."""
    data = yaml.safe_load(parameters.read_text())
    data["lio_sam"].update(
        {
            "extrinsicTrans": [0, 0, 0],
            "extrinsicRot": [1, 0, 0, 0, 1, 0, 0, 0, 1],
            "extrinsicRPY": [1, 0, 0, 0, 1, 0, 0, 0, 1],
            "imuGravity": GRAVITY,
            "numberOfCores": 2,
            "useImuHeadingInitialization": False,
        }
    )
    config = workspace / "config.yaml"
    fixture_params = workspace / "params.yaml"
    fixture_params.write_text(yaml.safe_dump(data))
    config.write_text(
        yaml.safe_dump(
            {
                "dataset_root": str(workspace / "dataset"),
                "runs_root": str(workspace / "runs"),
                "slam_parameters": str(fixture_params),
            }
        )
    )
    experiment = workspace / "experiment.yaml"
    experiment.write_text(
        yaml.safe_dump(
            {
                "sequence": SEQUENCE,
                "warmup_seconds": WARMUP_SECONDS,
                "duration_seconds": DURATION_SECONDS,
                "step_seconds": STEP_SECONDS,
                "warmup_leaf_m": WARMUP_LEAF,
                "max_odometry_lag_seconds": 0.8,
                "max_gt_gap_seconds": 0.05,
                "minimum_coverage": MINIMUM_COVERAGE,
            }
        )
    )
    return config, experiment


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument(
        "--parameters",
        type=Path,
        default=Path("/opt/thesis_ros/share/lio_sam/config/params_mulran.yaml"),
    )
    arguments = parser.parse_args()
    generate(arguments.workspace.resolve() / "dataset")
    configure(arguments.workspace.resolve(), arguments.parameters)
