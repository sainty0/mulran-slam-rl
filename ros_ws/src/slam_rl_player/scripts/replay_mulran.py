#!/usr/bin/python3
# Copyright (c) 2026 sainty0
# SPDX-License-Identifier: MIT

"""Replay a bounded MulRan sensor interval on explicit ROS step commands."""

import argparse
import csv
import math
import queue
import stat
import sys
import time
from pathlib import Path
from typing import NamedTuple, Tuple, Union
from xmlrpc.client import ServerProxy

import numpy as np
import rospy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, NavSatFix, NavSatStatus, PointCloud2, PointField
from std_msgs.msg import Bool, Header, UInt64


NS_PER_SECOND = 1_000_000_000
ROS_TIME_END_NS = (1 << 32) * NS_PER_SECOND
BEAMS = 64
COLUMNS = 1024
SCAN_POINTS = BEAMS * COLUMNS
SCAN_BYTES = SCAN_POINTS * 4 * np.dtype("<f4").itemsize
CLOUD_DTYPE = np.dtype([("xyzi", "<f4", (4,)), ("ring", "<i4")])
POINT_RINGS = np.tile(np.arange(BEAMS, dtype=np.int32), COLUMNS)


class Event(NamedTuple):
    stamp_ns: int
    sensor: str
    payload: Union[Path, Tuple[float, ...]]


def read_rows(path, field_count, start_ns, end_ns):
    previous_stamp = -1
    with path.open(newline="", encoding="utf-8") as source:
        for line, row in enumerate(csv.reader(source), 1):
            try:
                if len(row) != field_count:
                    raise ValueError(f"expected {field_count} fields, got {len(row)}")
                stamp_ns = int(row[0])
                if not previous_stamp < stamp_ns < ROS_TIME_END_NS:
                    raise ValueError("timestamps must be valid ROS times in strictly ascending order")
                previous_stamp = stamp_ns
                if not start_ns <= stamp_ns < end_ns:
                    continue
                values = tuple(float(value) for value in row[1:])
                if not all(math.isfinite(value) for value in values):
                    raise ValueError("non-finite sensor value")
            except ValueError as error:
                raise ValueError(f"{path}:{line}: {error}") from error
            yield stamp_ns, values


def load_events(directory, start_ns, end_ns, allow_missing_scans):
    sensors = directory / "sensor_data"
    events = []
    missing_scans = 0
    for stamp_ns, _ in read_rows(sensors / "ouster_front_stamp.csv", 1, start_ns, end_ns):
        path = sensors / "Ouster" / f"{stamp_ns}.bin"
        try:
            metadata = path.stat()
        except FileNotFoundError:
            if not allow_missing_scans:
                raise
            missing_scans += 1
            continue
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_size != SCAN_BYTES:
            raise ValueError(f"{path}: expected a {SCAN_BYTES}-byte OS1-64 scan")
        events.append(Event(stamp_ns, "lidar", path))

    for sensor, filename, field_count in (("imu", "xsens_imu.csv", 17), ("gps", "gps.csv", 13)):
        for stamp_ns, values in read_rows(sensors / filename, field_count, start_ns, end_ns):
            events.append(Event(stamp_ns, sensor, values))

    events.sort(key=lambda event: event.stamp_ns)
    if not events:
        raise ValueError("the requested interval has no publishable sensor events")
    return events, missing_scans


def ros_time(stamp_ns):
    return rospy.Time(*divmod(stamp_ns, NS_PER_SECOND))


def read_scan(path):
    raw = path.read_bytes()
    if len(raw) != SCAN_BYTES:
        raise ValueError(f"{path}: expected {SCAN_BYTES} bytes, got {len(raw)}")
    xyzi = np.frombuffer(raw, dtype="<f4").reshape(SCAN_POINTS, 4)
    if not np.isfinite(xyzi).all():
        raise ValueError(f"{path}: non-finite LiDAR point value")
    cloud = np.empty(SCAN_POINTS, dtype=CLOUD_DTYPE)
    cloud["xyzi"] = xyzi
    cloud["ring"] = POINT_RINGS
    return cloud.tobytes()


def lidar_message(stamp, path):
    fields = [
        PointField(name=name, offset=4 * index, datatype=PointField.FLOAT32, count=1)
        for index, name in enumerate(("x", "y", "z", "intensity"))
    ]
    fields.append(PointField(name="ring", offset=16, datatype=PointField.INT32, count=1))
    return PointCloud2(
        header=Header(stamp=stamp, frame_id="os1_lidar"),
        height=1,
        width=SCAN_POINTS,
        fields=fields,
        is_bigendian=False,
        point_step=CLOUD_DTYPE.itemsize,
        row_step=SCAN_POINTS * CLOUD_DTYPE.itemsize,
        data=read_scan(path),
        is_dense=True,
    )


def imu_message(stamp, values):
    msg = Imu(header=Header(stamp=stamp, frame_id="imu_link"))
    msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w = values[:4]
    msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = values[7:10]
    msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z = values[10:13]
    return msg


def gps_message(stamp, values):
    return NavSatFix(
        header=Header(stamp=stamp, frame_id="navsat_link"),
        status=NavSatStatus(status=NavSatStatus.STATUS_FIX, service=NavSatStatus.SERVICE_GPS),
        latitude=values[0],
        longitude=values[1],
        altitude=values[2],
        position_covariance=values[3:12],
        position_covariance_type=NavSatFix.COVARIANCE_TYPE_KNOWN,
    )


def subscriber_connected(topic, subscriber):
    with ServerProxy(rospy.get_node_uri()) as node:
        code, message, connections = node.getBusInfo(rospy.get_name())
    if code != 1:
        raise RuntimeError(f"cannot query ROS connections: {message}")
    return any(
        peer == subscriber and direction == "o" and name == topic and connected
        for _, peer, direction, _, name, connected, *_ in connections
    )


class Replay:
    def __init__(self, args, events):
        self.start_ns = args.start_ns
        self.end_ns = args.end_ns
        self.rate = args.rate
        self.events = events
        self.next_index = 0
        self.boundary_ns = self.start_ns
        self.last_published_ns = None
        self.commands = queue.Queue(maxsize=1)

        self.publishers = {
            "lidar": rospy.Publisher("/os1_points", PointCloud2, queue_size=8, tcp_nodelay=True),
            "imu": rospy.Publisher("/imu/data_raw", Imu, queue_size=256, tcp_nodelay=True),
            "gps": rospy.Publisher("/gps/fix", NavSatFix, queue_size=8, tcp_nodelay=True),
        }
        self.clock = rospy.Publisher("/clock", Clock, queue_size=256, tcp_nodelay=True)
        self.completed = rospy.Publisher("/file_player_step_completed", UInt64, queue_size=8)
        self.ready = rospy.Publisher("/file_player_ready", Bool, queue_size=1, latch=True)
        self.advance = rospy.Subscriber(
            "/file_player_advance_to", UInt64, self.enqueue_boundary, queue_size=1
        )

    def enqueue_boundary(self, message):
        try:
            self.commands.put_nowait(message.data)
        except queue.Full:
            rospy.logwarn("Ignoring boundary %d because a command is pending", message.data)

    def wait_for_consumers(self, timeout, imu_subscriber):
        deadline = time.monotonic() + timeout
        while not rospy.is_shutdown():
            missing = [
                sensor for sensor in ("lidar", "imu")
                if self.publishers[sensor].get_num_connections() == 0
            ]
            if imu_subscriber and not subscriber_connected(self.publishers["imu"].name, imu_subscriber):
                missing.append(f"imu subscriber {imu_subscriber}")
            if not missing:
                self.ready.publish(Bool(data=True))
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"no subscriber connected for {', '.join(missing)}")
            time.sleep(min(0.05, remaining))

    def run(self):
        while not rospy.is_shutdown():
            try:
                boundary_ns = self.commands.get(timeout=0.1)
            except queue.Empty:
                continue
            self.step(boundary_ns)

    def step(self, boundary_ns):
        if not self.boundary_ns < boundary_ns <= self.end_ns:
            rospy.logwarn("Ignoring stale or out-of-range boundary %d", boundary_ns)
            return
        if self.last_published_ns is None and self.events[0].stamp_ns >= boundary_ns:
            rospy.logwarn("Ignoring boundary %d before the first publishable event", boundary_ns)
            return

        message_builders = {"lidar": lidar_message, "imu": imu_message, "gps": gps_message}
        wall_start = time.monotonic()
        source_start = (
            self.events[self.next_index].stamp_ns if self.next_index < len(self.events) else boundary_ns
        )
        while self.next_index < len(self.events):
            event = self.events[self.next_index]
            if event.stamp_ns >= boundary_ns or rospy.is_shutdown():
                break

            stamp = ros_time(event.stamp_ns)
            message = message_builders[event.sensor](stamp, event.payload)
            offset = (event.stamp_ns - source_start) / NS_PER_SECOND / self.rate
            while not rospy.is_shutdown():
                wait = offset - (time.monotonic() - wall_start)
                if wait <= 0:
                    break
                time.sleep(min(0.05, wait))
            if rospy.is_shutdown():
                return

            self.clock.publish(Clock(clock=stamp))
            self.publishers[event.sensor].publish(message)
            self.last_published_ns = event.stamp_ns
            self.next_index += 1

        if not rospy.is_shutdown():
            self.boundary_ns = boundary_ns
            self.completed.publish(UInt64(data=self.last_published_ns))


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", required=True, type=Path, help="MulRan sequence root")
    parser.add_argument("--start-ns", required=True, type=int, help="inclusive first source time")
    parser.add_argument("--end-ns", required=True, type=int, help="exclusive last source time")
    parser.add_argument("--rate", type=float, default=1.0, help="playback rate (default: 1)")
    parser.add_argument(
        "--wait-for-consumers", type=float, default=30.0, help="subscriber timeout in wall seconds"
    )
    parser.add_argument("--require-imu-subscriber", help="absolute ROS node name that must receive IMU")
    parser.add_argument("--allow-missing-scans", action="store_true", help="skip absent Ouster scans")
    args = parser.parse_args(argv)
    if not 0 <= args.start_ns < args.end_ns <= ROS_TIME_END_NS:
        parser.error("--start-ns and --end-ns must bound a non-empty ROS timestamp interval")
    if not math.isfinite(args.rate) or args.rate <= 0:
        parser.error("--rate must be positive and finite")
    if not math.isfinite(args.wait_for_consumers) or args.wait_for_consumers < 0:
        parser.error("--wait-for-consumers must be non-negative and finite")
    return args


def main():
    args = parse_args(rospy.myargv()[1:])
    try:
        events, missing = load_events(args.dir, args.start_ns, args.end_ns, args.allow_missing_scans)
    except (OSError, ValueError) as error:
        print(f"MulRan replay: {error}", file=sys.stderr)
        return 1

    rospy.init_node("slam_rl_player")
    if missing:
        rospy.logwarn("Skipping %d missing LiDAR scans in the requested interval", missing)
    replay = Replay(args, events)
    try:
        replay.wait_for_consumers(args.wait_for_consumers, args.require_imu_subscriber)
        replay.run()
    except (OSError, RuntimeError, ValueError) as error:
        rospy.logfatal("MulRan replay: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
