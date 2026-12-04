"""Owned ROS replay session and the learning backend adapter."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.parse import urlsplit
from uuid import uuid4

from .replay_protocol import Snapshot
from .scoring import Pose, read_tum, score_poses

SECOND = 1_000_000_000
LEAF_REQUEST = "/lio_sam/params/mapping_surf_leaf_size"
LEAF_APPLIED = LEAF_REQUEST + "_applied"
PROCESSING = "/lio_sam/mapping/processing"
ODOMETRY = "/lio_sam/mapping/odometry_incremental"
TRACKING_LOST = "/lio_sam/imu/tracking_lost"
ADVANCE = "/file_player_advance_to"
COMPLETE = "/file_player_step_completed"
READY = "/file_player_ready"
FIELDS = (
    "pts_per_scan_mean", "pts_per_scan_std", "scan_rate_hz", "surf_pts_mean",
    "surf_pts_std", "corner_pts_mean", "corner_pts_std", "odom_rate_hz",
    "pose_dropouts_s", "vel_norm_mean", "vel_norm_std", "acc_jolt_mean",
    "imu_ang_vel_rms", "imu_lin_acc_rms", "planarity_ratio_mean", "action_last",
)


class ReplayError(RuntimeError):
    """Replay did not produce a trustworthy transition."""

    def __init__(self, message, *, kind="protocol"):
        super().__init__(message)
        self.kind = kind


class ReplayTimeout(ReplayError):
    """A healthy process did not acknowledge or produce a message in time."""


@dataclass(frozen=True)
class ReplaySpec:
    sequence_id: str
    dataset_root: Path
    ground_truth: Path
    parameters: Path
    start_ns: int
    scored_start_ns: int
    end_ns: int
    step_ns: int
    rate: float
    max_lag_ns: int
    max_gt_gap_ns: int
    allow_missing_scans: bool
    warmup_leaf_m: float = 0.4
    startup_timeout: float = 45.0

    def __post_init__(self):
        if not self.start_ns < self.scored_start_ns < self.end_ns:
            raise ValueError("replay needs a nonempty warmup and scored interval")
        if min(self.step_ns, self.max_lag_ns, self.max_gt_gap_ns) <= 0:
            raise ValueError("step and gap limits must be positive")
        if not math.isfinite(self.rate) or self.rate <= 0:
            raise ValueError("playback rate must be positive")
        if not math.isfinite(self.warmup_leaf_m) or self.warmup_leaf_m <= 0:
            raise ValueError("warmup leaf must be positive")


class OwnedProcesses:
    def __init__(self):
        self.children = []

    def start(self, argv, log, env):
        with log.open("wb") as output:
            child = subprocess.Popen(
                argv, stdout=output, stderr=subprocess.STDOUT,
                env=env, start_new_session=True,
            )
        self.children.append((child, log))

    def check(self):
        for child, log in self.children:
            if child.poll() is not None:
                kind = "player_exit" if log.name == "player.log" else "stack_exit"
                raise ReplayError(f"{child.args[0]} exited with {child.returncode}; see {log}", kind=kind)

    def close(self):
        for child, _ in reversed(self.children):
            # The child owns its process group. Flush native and ROS log output first.
            for signum, timeout in [(signal.SIGINT, 6), (signal.SIGTERM, 2), (signal.SIGKILL, 2)]:
                try:
                    os.killpg(child.pid, signum)
                except ProcessLookupError:
                    break
                try:
                    child.wait(timeout=timeout)
                    break
                except subprocess.TimeoutExpired:
                    continue
            child.poll()
        self.children.clear()


class Bridge:
    def __init__(self, uri, processes, on_message, timeout):
        import websocket

        self._websocket = websocket
        self._check = processes.check
        self._on_message = on_message
        deadline = time.monotonic() + timeout
        while True:
            self._check()
            try:
                self.socket = websocket.create_connection(uri, timeout=0.5)
                break
            except (OSError, websocket.WebSocketException) as error:
                if time.monotonic() >= deadline:
                    raise ReplayError(f"cannot connect to rosbridge at {uri}: {error}", kind="transport") from error
                time.sleep(0.15)

    def send(self, operation, **payload):
        self.socket.send(json.dumps({"op": operation, **payload}, allow_nan=False))

    def receive(self, timeout):
        self.socket.settimeout(max(0.01, min(timeout, 0.25)))
        try:
            frame = self.socket.recv()
        except self._websocket.WebSocketTimeoutException:
            return {}
        except (OSError, self._websocket.WebSocketException) as error:
            raise ReplayError(f"rosbridge stream closed: {error}", kind="transport") from error
        if not frame:
            raise ReplayError("rosbridge returned an empty frame", kind="transport")
        message = json.loads(frame)
        if message.get("op") == "publish":
            self._on_message(message["topic"], message["msg"])
        elif message.get("op") == "status" and message.get("level") == "error":
            raise ReplayError(f"rosbridge rejected a request: {message.get('msg')}")
        return message

    def wait(self, condition, timeout, description, *, kind="timeout"):
        deadline = time.monotonic() + timeout
        while not condition():
            self._check()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ReplayTimeout(f"timed out waiting for {description}", kind=kind)
            self.receive(remaining)

    def trigger(self, service):
        request_id = uuid4().hex
        self.send("call_service", id=request_id, service=service, args={})
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            self._check()
            reply = self.receive(deadline - time.monotonic())
            if reply.get("op") == "service_response" and reply.get("id") == request_id:
                values = reply.get("values", {})
                if not reply.get("result") or not values.get("success"):
                    raise ReplayError(f"{service} failed: {values}")
                return values.get("message", "")
        raise ReplayTimeout(f"timed out calling {service}", kind="metrics_timeout")

    def close(self):
        self.socket.close(timeout=0.5)


def _ensure_private_port(host, port):
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
        except OSError as error:
            raise ReplayError(f"{host}:{port} is unavailable; replay needs a private ROS instance") from error


class LiveBackend:
    """Advance source windows and wait for both player completion and fresh odometry."""

    def __init__(self, spec, output):
        self.spec = spec
        self.output = output
        self.ground_truth = read_tum(spec.ground_truth)
        self.gt_stamps = tuple(pose.timestamp_ns for pose in self.ground_truth)
        self.processes = OwnedProcesses()
        self.bridge = None
        self.directory = None
        self.trajectory = None
        self.actions = None
        self.poses = deque()

    def _message(self, topic, msg):
        if topic == ODOMETRY:
            stamp = msg["header"]["stamp"]
            stamp_ns = int(stamp["secs"]) * SECOND + int(stamp["nsecs"])
            if self.poses and stamp_ns <= self.poses[-1].timestamp_ns:
                return
            payload = msg["pose"]["pose"]
            pos = tuple(float(payload["position"][k]) for k in "xyz")
            quat = tuple(float(payload["orientation"][k]) for k in "xyzw")
            if not all(map(math.isfinite, (*pos, *quat))) or not math.isclose(
                math.sqrt(sum(v*v for v in quat)), 1, abs_tol=0.005,
            ):
                raise ReplayError("received an invalid SLAM pose")
            self.poses.append(Pose(stamp_ns, pos, quat))
            while self.poses[0].timestamp_ns < stamp_ns - 5 * SECOND:
                self.poses.popleft()
            self.trajectory.write(
                f"{stamp_ns // SECOND}.{stamp_ns % SECOND:09d} "
                + " ".join(f"{value:.12g}" for value in (*pos, *quat))
                + "\n"
            )
        elif topic == PROCESSING:
            stamp = msg["header"]["stamp"]
            stamp_ns = int(stamp["secs"]) * SECOND + int(stamp["nsecs"])
            value = float(msg["vector"]["x"])
            if not math.isfinite(value) or value < 0:
                raise ReplayError("received invalid mapping processing time")
            self.processing.append((stamp_ns, value))
        elif topic == TRACKING_LOST:
            stamp = msg["data"]
            self.tracking_losses.append(int(stamp["secs"]) * SECOND + int(stamp["nsecs"]))
        else:
            self.events[topic] = (self.events.get(topic, (0, None))[0] + 1, msg["data"])

    def reset(self, seed=None, options=None):
        del seed, options
        self.close()
        self.episode_id = uuid4().hex
        self.directory = self.output / "episodes" / self.episode_id
        self.directory.mkdir(parents=True)
        self.trajectory = (self.directory / "estimate.tum").open("w", buffering=1)
        self.actions = (self.directory / "steps.jsonl").open("w", buffering=1)
        self.events = {}
        self.processing = []
        self.tracking_losses = []
        self.last_snapshot = None
        self.poses.clear()
        self.snapshot_sequence = 0
        self.boundary = self.spec.start_ns
        self.step_number = 0
        try:
            self._start()
            return self._advance(self.spec.warmup_leaf_m, self.spec.scored_start_ns)
        except BaseException:
            self.close()
            raise

    def _start(self):
        spec = self.spec
        master = urlsplit(os.environ.get("ROS_MASTER_URI", "http://127.0.0.1:11311"))
        if master.hostname not in {"127.0.0.1", "localhost"} or master.port is None:
            raise ReplayError("set ROS_MASTER_URI to a private localhost port")
        bridge_port = int(os.environ.get("SLAM_BRIDGE_PORT", "9090"))
        _ensure_private_port("127.0.0.1", master.port)
        _ensure_private_port("127.0.0.1", bridge_port)
        learning_bin = Path(sys.prefix) / "bin" if sys.prefix != sys.base_prefix else None
        # ROS node scripts use the system Python and its apt-installed modules.
        ros_path = os.pathsep.join(path for path in os.get_exec_path() if Path(path) != learning_bin)
        env = {
            **os.environ, "PATH": ros_path, "ROS_MASTER_URI": master.geturl(),
            "ROS_LOG_DIR": str(self.directory / "ros"),
        }
        self.processes.start(
            ["roslaunch", "-p", str(master.port), "metric_pkg", "thesis_replay.launch",
             f"params_file:={spec.parameters}",
             f"save_pcd_directory:={self.directory / 'mapping'}/",
             f"bridge_port:={bridge_port}"], self.directory / "stack.log", env,
        )
        self.bridge = Bridge(f"ws://127.0.0.1:{bridge_port}", self.processes, self._message, spec.startup_timeout)
        for topic, message_type in [
            (ODOMETRY, "nav_msgs/Odometry"), (PROCESSING, "geometry_msgs/Vector3Stamped"),
            (TRACKING_LOST, "std_msgs/Time"),
            (LEAF_APPLIED, "std_msgs/Float32"), (COMPLETE, "std_msgs/UInt64"),
            (READY, "std_msgs/Bool"),
        ]:
            self.bridge.send("subscribe", topic=topic, type=message_type)
        self.bridge.send("advertise", topic=LEAF_REQUEST, type="std_msgs/Float32")
        self.bridge.send("advertise", topic=ADVANCE, type="std_msgs/UInt64")
        player = [
            "rosrun", "slam_rl_player", "replay_mulran.py", "--dir", str(spec.dataset_root),
            "--rate", str(spec.rate), "--start-ns", str(spec.start_ns), "--end-ns", str(spec.end_ns),
            "--wait-for-consumers", str(spec.startup_timeout),
            "--require-imu-subscriber", "/lio_sam_imuPreintegration",
        ]
        if spec.allow_missing_scans:
            player.append("--allow-missing-scans")
        self.processes.start(player, self.directory / "player.log", env)
        self.bridge.wait(lambda: bool(self.events.get(READY, (0, False))[1]), spec.startup_timeout, "player readiness")
        effective = subprocess.run(
            ["rosparam", "get", "/lio_sam"], env=env, check=True,
            capture_output=True, text=True, timeout=10,
        )
        (self.directory / "effective-params.yaml").write_text(effective.stdout)

    def _apply(self, leaf):
        previous = self.events.get(LEAF_APPLIED, (0, None))[0]

        def confirmed():
            count, applied = self.events.get(LEAF_APPLIED, (0, None))
            return count > previous and math.isclose(float(applied), leaf, rel_tol=1e-5)

        for _ in range(4):
            self.bridge.send("publish", topic=LEAF_REQUEST, msg={"data": leaf})
            try:
                self.bridge.wait(confirmed, 1.0, "the applied voxel size")
                return float(self.events[LEAF_APPLIED][1])
            except ReplayTimeout:
                continue
        raise ReplayTimeout("mapping did not acknowledge the requested voxel size", kind="action_timeout")

    def _tracking_loss_stamp(self, boundary):
        # The estimator can deliver a correction from an earlier replay window.
        return next((stamp for stamp in self.tracking_losses if self.spec.start_ns <= stamp < boundary), None)

    def _tracking_loss(self, applied, start, boundary, published):
        stamp = self._tracking_loss_stamp(boundary)
        if stamp is None:
            return None
        reason = "SC-LIO-SAM reset IMU preintegration after detecting divergence"
        self.actions.write(json.dumps({
            "episode_id": self.episode_id, "step": self.step_number,
            "source_start_ns": start, "source_end_ns": boundary, "published_ns": published,
            "applied_leaf_m": applied, "tracking_loss_ns": stamp, "status": "tracking_lost",
            "failure_reason": reason, "fresh_samples": 0,
        }) + "\n")
        if self.last_snapshot is None:
            raise ReplayError(f"{reason} during warmup", kind="tracking_lost")
        self.boundary = boundary
        self.last_snapshot = replace(
            self.last_snapshot, step=self.step_number, stamp_ns=published, applied_leaf_m=applied,
            ape_m=0, processing_s=0, status="tracking_lost", fresh_samples=0, failure_reason=reason,
        )
        return self.last_snapshot

    def _advance(self, leaf, boundary):
        spec = self.spec
        start = self.boundary
        old_odom = self.poses[-1].timestamp_ns if self.poses else start - 1
        applied = self._apply(leaf)
        self.bridge.trigger("/rl_metrics/reset")
        self.processing.clear()
        previous = self.events.get(COMPLETE, (0, 0))[0]
        self.bridge.send("publish", topic=ADVANCE, msg={"data": boundary})
        timeout = (boundary - start) / SECOND / spec.rate + 12
        self.bridge.wait(
            lambda: self.events.get(COMPLETE, (0, 0))[0] > previous,
            timeout, f"player completion at {boundary}", kind="player_timeout",
        )
        published = int(self.events[COMPLETE][1])
        if not start <= published < boundary or boundary - published > spec.max_lag_ns:
            raise ReplayError("player completion does not cover the requested source window")
        def ready():
            if self._tracking_loss_stamp(boundary) is not None:
                return True
            return (bool(self.poses) and self.poses[-1].timestamp_ns > old_odom
                    and self.poses[-1].timestamp_ns >= max(start, published - spec.max_lag_ns)
                    and any(start <= stamp < boundary for stamp, _ in self.processing))

        self.bridge.wait(ready, 6, "fresh, aligned odometry and processing samples", kind="odometry_timeout")
        loss = self._tracking_loss(applied, start, boundary, published)
        if loss is not None:
            return loss
        metrics = json.loads(self.bridge.trigger("/rl_metrics/snapshot"))
        loss = self._tracking_loss(applied, start, boundary, published)
        if loss is not None:
            return loss
        sequence = metrics.get("snapshot_sequence", 0)
        # ROS converts seconds to float for this field. The trajectory retains exact stamps.
        newest = metrics.get("last_odometry_seconds")
        if (metrics.get("schema_version") != 1 or sequence <= self.snapshot_sequence
                or not newest or round(newest * SECOND) + 1_000 < max(start, published - spec.max_lag_ns)):
            raise ReplayError("metrics snapshot is stale or uses an unsupported schema", kind="invalid_measurement")
        self.snapshot_sequence = sequence
        latest = self.poses[-1].timestamp_ns
        lookback = [pose for pose in self.poses if pose.timestamp_ns >= latest - 3 * SECOND]
        try:
            ape = score_poses(
                lookback, self.ground_truth, max_gap_ns=spec.max_gt_gap_ns,
                ground_truth_stamps=self.gt_stamps, allow_degenerate=True,
            ).ape_rmse_m
        except ValueError as error:
            raise ReplayError(f"cannot score the rolling odometry window: {error}") from error
        fresh = sum(p.timestamp_ns >= start and p.timestamp_ns > old_odom for p in self.poses)
        self.boundary = boundary
        status = "completed" if boundary >= spec.end_ns else "running"
        timings = [value for stamp, value in self.processing if start <= stamp < boundary]
        processing = sum(timings) / len(timings)
        scalars = [float(metrics[k]) for k in FIELDS]
        scalars[-1] = applied
        tokens = metrics["variable_tokens"]
        if not tokens:
            raise ReplayError("metrics exporter returned no recent scan tokens")
        self.actions.write(json.dumps({
            "episode_id": self.episode_id, "step": self.step_number,
            "source_start_ns": start, "source_end_ns": boundary,
            "published_ns": published, "odometry_ns": latest,
            "requested_leaf_m": leaf, "applied_leaf_m": applied,
            "processing_s": processing, "processing_samples": len(timings),
            "fresh_samples": fresh, "rolling_ape_m": ape, "status": status,
        }, allow_nan=False) + "\n")
        self.last_snapshot = Snapshot(
            episode_id=self.episode_id, step=self.step_number, stamp_ns=latest,
            scalars=scalars, tokens=tokens, critic=metrics["critique_tail"],
            applied_leaf_m=applied, ape_m=ape, processing_s=processing,
            status=status, fresh_samples=fresh,
        )
        return self.last_snapshot

    def step(self, leaf_m, *, episode_id, step):
        if episode_id != self.episode_id or step != self.step_number + 1:
            raise ReplayError("action has the wrong episode or step")
        if self.boundary >= self.spec.end_ns or (
                self.last_snapshot is not None and self.last_snapshot.status == "tracking_lost"):
            raise ReplayError("episode has ended; reset before stepping")
        self.step_number = step
        return self._advance(leaf_m, min(self.boundary + self.spec.step_ns, self.spec.end_ns))

    def close(self):
        try:
            if self.bridge is not None:
                self.bridge.close()
        finally:
            self.bridge = None
            self.processes.close()
            for stream in (self.trajectory, self.actions):
                if stream is not None:
                    stream.close()
            self.trajectory = self.actions = None
