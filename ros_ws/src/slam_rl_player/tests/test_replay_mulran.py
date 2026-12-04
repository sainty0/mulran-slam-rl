# Copyright (c) 2026 sainty0
# SPDX-License-Identifier: MIT

import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from replay_mulran import SCAN_BYTES, load_events, read_scan, ros_time


class DatasetTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.sensors = self.root / "sensor_data"
        (self.sensors / "Ouster").mkdir(parents=True)
        (self.sensors / "ouster_front_stamp.csv").write_text("100\n120\n140\n")
        (self.sensors / "xsens_imu.csv").write_text(
            "120" + ",0" * 16 + "\n130" + ",0" * 16 + "\n"
        )
        (self.sensors / "gps.csv").write_text("125" + ",0" * 12 + "\n")
        self.scan = self.sensors / "Ouster" / "120.bin"
        self.scan.write_bytes(bytes(SCAN_BYTES))

    def test_requested_interval_and_ties(self):
        events, missing = load_events(self.root, 120, 140, False)
        self.assertEqual(missing, 0)
        self.assertEqual(
            [(event.stamp_ns, event.sensor) for event in events],
            [(120, "lidar"), (120, "imu"), (125, "gps"), (130, "imu")],
        )

    def test_missing_and_malformed_files(self):
        with self.assertRaises(FileNotFoundError):
            load_events(self.root, 120, 141, False)
        events, missing = load_events(self.root, 120, 141, True)
        self.assertEqual(missing, 1)
        self.assertEqual([event.stamp_ns for event in events], [120, 120, 125, 130])

        self.scan.write_bytes(b"\0")
        with self.assertRaisesRegex(ValueError, "expected a .* scan"):
            load_events(self.root, 120, 141, True)

    def test_cloud_layout_and_finite_points(self):
        point = struct.pack("<ffff", 5.5, -1.0, 2.5, 14.0)
        self.scan.write_bytes(point * (SCAN_BYTES // len(point)))
        cloud = read_scan(self.scan)
        self.assertEqual(struct.unpack_from("<ffffi", cloud, 63 * 20), (5.5, -1.0, 2.5, 14.0, 63))
        self.assertEqual(struct.unpack_from("<ffffi", cloud, 64 * 20), (5.5, -1.0, 2.5, 14.0, 0))

        self.scan.write_bytes(struct.pack("<f", float("nan")) + bytes(SCAN_BYTES - 4))
        with self.assertRaisesRegex(ValueError, "non-finite LiDAR"):
            read_scan(self.scan)

    def test_integer_ros_stamp(self):
        stamp = ros_time(1_564_718_055_806_237_945)
        self.assertEqual((stamp.secs, stamp.nsecs), (1_564_718_055, 806_237_945))


if __name__ == "__main__":
    unittest.main()
